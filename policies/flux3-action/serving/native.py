"""Adapt DROID observations and physical action prefixes to FluxActionPolicy.

Adds 24 GB MIG-safe text-encoder modes ('cpu', 'gpu_int8', 'offload', 'gpu'),
unused vision-tower pruning, fixed-length prompt bucketing (preventing runtime
torch.compile recompiles), and cache-miss latency/VRAM logging.
"""

from __future__ import annotations

import gc
import logging
import time
from types import MethodType

import numpy as np
import torch
import torch.nn.functional as F
from flux_action.policy import OBS_STATE, FluxActionPolicy
from flux_action.serving import robolab
from torch import Tensor, nn

from . import keys

logger = logging.getLogger(__name__)

VALID_TEXT_ENCODER_MODES = ('cpu', 'gpu_int8', 'offload', 'gpu')


class LinearW8A16(nn.Module):
    """Per-output-channel symmetric INT8 weight-only linear layer (~50% VRAM vs BF16)."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        w_fp32 = linear.weight.detach().float()
        scale = (w_fp32.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        w_i8 = (w_fp32 / scale).round().clamp(-127, 127).to(torch.int8)
        self.register_buffer('weight_i8', w_i8.contiguous())
        self.register_buffer('scale', scale.to(torch.bfloat16).contiguous())
        if linear.bias is not None:
            self.register_buffer('bias', linear.bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight_i8.to(x.dtype) * self.scale.to(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, w, bias)


def _prune_unused_text_encoder_parts(encoder: nn.Module) -> None:
    """Remove visual tower and untied lm_head from Qwen3-VL text encoder.

    FLUX Action calls `self.model.model(input_ids=..., attention_mask=..., output_hidden_states=True)`
    with text-only inputs, so neither the vision encoder nor lm_head is ever executed.
    Removing them saves ~1.0-1.5 GB of RAM/VRAM and ensures `model.device` reflects `language_model`.
    """
    hf_model = getattr(encoder, 'model', None)
    if hf_model is None:
        return
    freed_params = 0

    inner = getattr(hf_model, 'model', None)
    if inner is not None and hasattr(inner, 'visual') and hasattr(inner, 'language_model'):
        visual = getattr(inner, 'visual', None)
        if isinstance(visual, nn.Module):
            freed_params += sum(p.numel() for p in visual.parameters())
            delattr(inner, 'visual')
            logger.info('Pruned unused Qwen3-VL visual tower (~%.1fM params)', freed_params / 1e6)

    lm_head = getattr(hf_model, 'lm_head', None)
    if isinstance(lm_head, nn.Module):
        embed = hf_model.get_input_embeddings() if hasattr(hf_model, 'get_input_embeddings') else None
        tied = (
            embed is not None
            and hasattr(embed, 'weight')
            and hasattr(lm_head, 'weight')
            and embed.weight.data_ptr() == lm_head.weight.data_ptr()
        )
        if not tied:
            lm_params = sum(p.numel() for p in lm_head.parameters())
            hf_model.lm_head = nn.Identity()
            logger.info('Pruned unused untied lm_head (~%.1fM params)', lm_params / 1e6)


def _quantize_text_encoder_int8(encoder: nn.Module) -> int:
    """Replace Linear layers in Qwen3-VL language_model transformer blocks with LinearW8A16."""
    hf_model = getattr(encoder, 'model', None)
    inner = getattr(hf_model, 'model', None) if hf_model is not None else None
    lm = getattr(inner, 'language_model', None) if inner is not None else None
    layers = getattr(lm, 'layers', None) if lm is not None else None
    if layers is None:
        logger.warning('Could not locate language_model.layers for INT8 quantization; keeping BF16')
        return 0

    replaced = 0

    def _replace_recursive(module: nn.Module) -> None:
        nonlocal replaced
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, child_name, LinearW8A16(child))
                replaced += 1
            else:
                _replace_recursive(child)

    _replace_recursive(layers)
    gc.collect()
    return replaced


def _gpu_vram_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 * 1024)


def _gpu_peak_vram_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


class Policy:
    def __init__(
        self,
        checkpoint: str,
        revision: str | None,
        subfolder: str | None,
        *,
        device: str = 'cuda',
        compile_dit: bool = True,
        text_encoder_mode: str = 'cpu',
        text_fixed_length: int = 80,
        rtc: bool = False,
    ):
        if text_encoder_mode not in VALID_TEXT_ENCODER_MODES:
            raise ValueError(f'text_encoder_mode must be one of {VALID_TEXT_ENCODER_MODES}, got {text_encoder_mode!r}')
        self.text_encoder_mode = text_encoder_mode
        self.text_fixed_length = int(text_fixed_length)
        self.text_encode_misses = 0

        target_device = torch.device(device)
        t0 = time.perf_counter()
        policy = FluxActionPolicy.from_pretrained(checkpoint, revision=revision, subfolder=subfolder, device='cpu')
        config = policy.config
        if config.camera_layout != 'droid' or config.inference_profile != 'default' or config.action_dim != 8:
            raise ValueError('FLUX serving requires a single-observation DROID checkpoint with eight action dimensions')
        if rtc and (
            config.rtc_max_prefix <= 0
            or config.quantization is not None
            or config.action_parameterization not in ('absolute', 'joint_relative')
        ):
            raise ValueError(
                'RTC requires a BF16 checkpoint trained with rtc_max_prefix and absolute or joint_relative actions'
            )

        _prune_unused_text_encoder_parts(policy.text_encoder)
        if text_encoder_mode == 'gpu_int8':
            n_q = _quantize_text_encoder_int8(policy.text_encoder)
            logger.info('Quantized %d Qwen3-VL Linear layers to W8A16 before GPU placement', n_q)

        # CUDA graph capture must be initialized outside inference mode before compiled DiT warm-up.
        self._first_graph = torch.cuda.CUDAGraph() if target_device.type == 'cuda' else None
        if self._first_graph is not None:
            with torch.cuda.graph(self._first_graph):
                torch.zeros(1, device=target_device)

        # Keep text_encoder off GPU during prepare_serving_policy for both 'cpu' and 'offload' modes.
        offload_during_prepare = text_encoder_mode in ('cpu', 'offload')
        self._policy = robolab.prepare_serving_policy(
            policy,
            device=target_device,
            dtype='bfloat16',
            compile_dit=compile_dit,
            offload_text_encoder=offload_during_prepare,
            warmup=0,
        )

        # In 'cpu' mode, disable per-call GPU migration so Qwen3-VL stays strictly on CPU (0 MiB GPU spike).
        if text_encoder_mode == 'cpu':
            self._policy._offload_text_encoder = False
            self._policy.text_encoder.to('cpu')
            if target_device.type == 'cuda':
                torch.cuda.empty_cache()

        self._install_context_hook()
        logger.info(
            'Loaded FLUX 3 Action (%s) in %.1fs | text_encoder_mode=%s | fixed_length=%s | quant=%s | steps=%d | VRAM alloc=%.0f MiB',
            subfolder or 'root',
            time.perf_counter() - t0,
            self.text_encoder_mode,
            self.text_fixed_length or 'dynamic',
            self._policy.config.quantization,
            self._policy.config.num_inference_steps,
            _gpu_vram_mib(),
        )

    def _install_context_hook(self) -> None:
        fixed_len = self.text_fixed_length if self.text_fixed_length > 0 else None
        mode = self.text_encoder_mode

        def _fixed_context(pol: FluxActionPolicy, caption: str, device: torch.device):
            cache_key = caption if fixed_len is None else (caption, fixed_len)
            hit = pol._ctx_cache.get(cache_key)
            if hit is not None and hit[0].device == device:
                return hit
            t_enc = time.perf_counter()
            res = pol._contexts([caption], device, fixed_length=fixed_len)[0]
            dt_ms = (time.perf_counter() - t_enc) * 1000.0
            self.text_encode_misses += 1
            logger.debug(
                'Text encode miss (mode=%s, fixed_len=%s, chars=%d): %.1f ms | VRAM alloc=%.0f MiB peak=%.0f MiB',
                mode,
                fixed_len,
                len(caption),
                dt_ms,
                _gpu_vram_mib(),
                _gpu_peak_vram_mib(),
            )
            return res

        self._policy._context = MethodType(_fixed_context, self._policy)

    @property
    def config(self):
        return self._policy.config

    def reset_caches(self) -> None:
        """Clear warmup prompt caches while preserving compiled DiT graphs."""
        self._policy.reset()
        self.text_encode_misses = 0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def predict(self, observation: dict, committed_actions: np.ndarray | None, *, seed: int) -> np.ndarray:
        device = self._policy.device
        prepped = observation.get('_prepped_tensors')
        if prepped is not None:
            batch = {
                OBS_STATE: prepped['state'].to(device, non_blocking=True),
                keys.TASK: [observation[keys.PROMPT]],
            }
            for name, source in zip(self.config.camera_order, keys.CAMERAS, strict=True):
                batch[name] = prepped[source].to(device, non_blocking=True)
        else:
            state = robolab.observation_state(observation, self.config.action_dim)
            batch = {OBS_STATE: torch.from_numpy(state)[None].to(device), keys.TASK: [observation[keys.PROMPT]]}
            for name, source in zip(self.config.camera_order, keys.CAMERAS, strict=True):
                image = np.asarray(observation[source])
                if image.dtype != np.uint8 or image.shape != (keys.VIEW_SIZE[1], keys.VIEW_SIZE[0], 3):
                    raise ValueError(f'{source} must be a uint8 RGB image of shape (360, 640, 3)')
                batch[name] = torch.from_numpy(np.require(image, requirements=['C', 'W'])).permute(2, 0, 1)[None].to(device)
        committed = None if committed_actions is None else torch.from_numpy(committed_actions)[None].to(device)
        self.config.inference_seed = seed
        actions = self._policy.predict_action_chunk(batch, committed_actions=committed)
        result = actions[0].detach().cpu().numpy().astype(np.float32)
        if result.shape != (self.config.chunk_size, 8) or not np.isfinite(result).all():
            raise ValueError('FLUX returned an invalid action chunk')
        return result

    def close(self) -> None:
        del self._policy
