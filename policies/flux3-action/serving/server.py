"""Serve FLUX 3 Action in its native interpreter through the thin model server."""

import asyncio
import logging
import math
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any

import configuronic as cfn
import numpy as np
from positronic_model_server.serialization import check_int_range
from positronic_model_server.server import Model, ModelServer, Session
from positronic_model_server.server_wire import ServedHostPort
from positronic_model_server.websocket_wire import WebsocketWire

from . import camera_detector, keys, recipe, splice_smoother

logger = logging.getLogger(__name__)


class _CompactLatencyLogger:
    """Periodic one-line latency summary (keeps cloud log tail compact under 1.75 MB cap)."""

    def __init__(self, *, every_calls: int = 50, every_sec: float = 30.0):
        self._lock = threading.Lock()
        self._every_calls = max(1, int(every_calls))
        self._every_sec = max(1.0, float(every_sec))
        self._total_calls = 0
        self._last_flush = time.monotonic()
        self._infer_ms: list[float] = []
        self._queue_ms: list[float] = []
        self._last_infer_ms: float = 0.0
        self._cam_canon = 0
        self._cam_swapped = 0
        self._cam_low_conf = 0

    def record_camera_order(self, swapped: bool, *, low_conf: bool = False) -> None:
        with self._lock:
            if swapped:
                self._cam_swapped += 1
            else:
                self._cam_canon += 1
            if low_conf:
                self._cam_low_conf += 1

    def record_infer(self, infer_ms: float) -> None:
        with self._lock:
            self._last_infer_ms = infer_ms

    def record_call(self, total_ms: float, *, text_misses: int = 0) -> None:
        with self._lock:
            self._total_calls += 1
            infer_ms = self._last_infer_ms
            queue_ms = max(0.0, total_ms - infer_ms)
            self._infer_ms.append(infer_ms)
            self._queue_ms.append(queue_ms)
            now = time.monotonic()
            if len(self._infer_ms) >= self._every_calls or (now - self._last_flush) >= self._every_sec:
                inf = np.asarray(self._infer_ms, dtype=np.float64)
                que = np.asarray(self._queue_ms, dtype=np.float64)
                logger.info(
                    'Stats: calls=%d (window=%d misses=%d cam_canon=%d cam_swap=%d cam_low=%d) infer_ms(p50=%.1f max=%.1f) queue_wait_ms(p50=%.1f max=%.1f)',
                    self._total_calls,
                    len(inf),
                    text_misses,
                    self._cam_canon,
                    self._cam_swapped,
                    self._cam_low_conf,
                    float(np.percentile(inf, 50)),
                    float(np.max(inf)),
                    float(np.percentile(que, 50)),
                    float(np.max(que)),
                )
                self._infer_ms.clear()
                self._queue_ms.clear()
                self._last_flush = now


def _cpu_prep_observation(observation: Any) -> Any:
    """Target 0: prepare contiguous CHW image + state tensors on CPU threads while GPU runs prior call."""
    if not isinstance(observation, dict) or keys.WRIST not in observation:
        return observation
    import torch  # noqa: PLC0415

    joints = np.asarray(observation[keys.JOINT_POSITION], dtype=np.float32)
    if joints.ndim == 2:
        joints = joints[-1]
    grip = np.asarray(observation[keys.GRIPPER_POSITION], dtype=np.float32).reshape(-1)
    state = np.concatenate([joints.reshape(-1), grip[-1:]]).astype(np.float32, copy=False)
    pin = torch.cuda.is_available()
    state_t = torch.from_numpy(np.ascontiguousarray(state))[None]
    prepped: dict[str, Any] = {'state': state_t.pin_memory() if pin else state_t}
    for source in keys.CAMERAS:
        image = np.asarray(observation[source])
        if image.dtype != np.uint8 or image.shape != (keys.VIEW_SIZE[1], keys.VIEW_SIZE[0], 3):
            return observation  # Let native.py raise its standard ValueError
        t = torch.from_numpy(np.require(image, requirements=['C', 'W'])).permute(2, 0, 1).contiguous()[None]
        prepped[source] = t.pin_memory() if pin else t
    obs_out = dict(observation)
    obs_out['_prepped_tensors'] = prepped
    return obs_out


class _CompactModelServer(ModelServer):
    """ModelServer subclass with periodic latency stats and Target 0 CPU-thread prep pipelining."""

    def __init__(self, load_model, *, stats: _CompactLatencyLogger, cpu_prep_pipeline: bool = True, **kwargs):
        super().__init__(load_model, **kwargs)
        self._stats = stats
        self._prep_pool = (
            ThreadPoolExecutor(max_workers=2, thread_name_prefix='flux-cpu-prep') if cpu_prep_pipeline else None
        )

    async def _infer_response(self, session, observation, started, decoded, received_ns) -> bytes:
        t0 = time.perf_counter()
        if isinstance(observation, dict):
            observation = dict(observation)
            observation['_req_enter_s'] = t0
        if self._prep_pool is not None:
            loop = asyncio.get_running_loop()
            observation = await loop.run_in_executor(self._prep_pool, _cpu_prep_observation, observation)
        resp = await super()._infer_response(session, observation, started, decoded, received_ns)
        total_ms = (time.perf_counter() - t0) * 1000.0
        misses = getattr(getattr(session, '_policy', None), 'text_encode_misses', 0)
        self._stats.record_call(total_ms, text_misses=misses)
        return resp


def _action_position(seconds: float, fps: float) -> float:
    position = seconds * fps
    nearest = round(position)
    return float(nearest) if math.isclose(position, nearest, rel_tol=0, abs_tol=1e-6) else position


class Flux3Session(Session):
    """Use recent round-trip durations to freeze the part of the plan executed during inference."""

    def __init__(
        self,
        policy: Any,
        client_stack: dict,
        *,
        rtc: dict[str, float] | None,
        stats: _CompactLatencyLogger | None = None,
        auto_camera_order: bool = False,
        enable_splice_smoother: bool = True,
        splice_blend_steps: int = 5,
    ):
        super().__init__(client_stack)
        self._policy = policy
        self._rtc = rtc
        self._stats = stats
        self._auto_camera_order = bool(auto_camera_order)
        self._camera_voter = (
            camera_detector.ShoulderCameraVoter(bounded_fallback=_env_flag('FLUX_CAMERA_BOUNDED_FALLBACK', default=True))
            if self._auto_camera_order
            else None
        )
        self._camera_reported = False
        self._smoother = (
            splice_smoother.SpliceSmoother(fps=policy.config.fps, blend_steps=splice_blend_steps)
            if enable_splice_smoother
            else None
        )
        self._latencies: deque[float] = deque(maxlen=5)
        self._recent_infer_s: deque[float] = deque(maxlen=5)
        self._queries = 0

    def _committed_actions(self, context: dict) -> np.ndarray | None:
        for timing in context[keys.CALL_TIMINGS]:
            elapsed = timing[keys.ELAPSED_SEC]
            if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError('elapsed_sec must be finite and nonnegative')
            self._latencies.append(elapsed)
        assert self._rtc is not None
        delay = max(self._latencies, default=0.0)
        if delay > self._rtc[keys.RTC.MAX_DELAY_SEC]:
            raise ValueError('Observed inference latency exceeds rtc.max_delay_sec')
        prefix = context[keys.RTC.ACTION_PREFIX]
        for name in (keys.RTC.CHUNK_OFFSET_SEC, keys.RTC.OBSERVATION_OFFSET_SEC):
            value = prefix[name]
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite seconds')
        fps = self._policy.config.fps
        offset = _action_position(prefix[keys.RTC.CHUNK_OFFSET_SEC], fps)
        if offset < 0 or not offset.is_integer():
            raise ValueError('The prefix must align with the preceding action grid')
        targets = prefix[keys.RTC.PREFIX_ACTIONS]
        if not isinstance(targets, list) or any(not isinstance(t, dict) or set(t) != {keys.ACTION} for t in targets):
            raise ValueError('RTC targets must contain action vectors')
        if not targets:
            return None
        if not self._queries or round(offset) + len(targets) > self._policy.config.chunk_size:
            raise ValueError('RTC prefix must fit a preceding prediction in this session')
        observation_offset = prefix[keys.RTC.OBSERVATION_OFFSET_SEC]
        if observation_offset > 0:
            raise ValueError('RTC prefix must cover the observation moment')
        actions = np.asarray([target[keys.ACTION] for target in targets], dtype=np.float32)
        if actions.shape != (len(targets), 8) or not np.isfinite(actions).all():
            raise ValueError('RTC actions must be finite eight-dimensional absolute commands')
        skipped = math.floor(_action_position(-observation_offset, fps))
        count = math.ceil(_action_position(delay, fps))
        committed = actions[skipped : skipped + count].copy()
        return committed if len(committed) else None

    def _extract_plan_prefix(self, context: dict) -> tuple[np.ndarray | None, float]:
        """Extract client-executing remaining actions and recent client latency for SpliceSmoother."""
        for timing in context.get(keys.CALL_TIMINGS, ()):
            elapsed = timing.get(keys.ELAPSED_SEC)
            if type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0:
                self._latencies.append(float(elapsed))
        delay = max(self._latencies, default=0.0)
        prefix = context.get(keys.RTC.ACTION_PREFIX)
        if not isinstance(prefix, dict):
            return None, delay
        targets = prefix.get(keys.RTC.PREFIX_ACTIONS)
        if not isinstance(targets, list) or not targets:
            return None, delay
        try:
            actions = np.asarray([t[keys.ACTION] for t in targets], dtype=np.float32)
            obs_offset = float(prefix.get(keys.RTC.OBSERVATION_OFFSET_SEC, 0.0))
            skipped = max(0, math.floor(_action_position(-obs_offset, self._policy.config.fps)))
            rem = actions[skipped:]
            return (rem if len(rem) > 0 else None), delay
        except Exception:
            return None, delay

    def infer(self, observation: Any) -> Any:
        req_enter_s: float | None = None
        if isinstance(observation, dict) and '_req_enter_s' in observation:
            observation = dict(observation)
            req_enter_s = float(observation.pop('_req_enter_s'))
        remaining_actions: np.ndarray | None = None
        client_delay_s = 0.0
        if self._rtc is None:
            committed = None
            if isinstance(observation, dict) and keys.RTC.FIELD in observation:
                if self._smoother is not None:
                    remaining_actions, client_delay_s = self._extract_plan_prefix(observation[keys.RTC.FIELD])
                else:
                    raise ValueError('This session does not enable RTC')
        else:
            committed = self._committed_actions(observation[keys.RTC.FIELD])
        if self._camera_voter is not None and isinstance(observation, dict):
            ext1 = np.asarray(observation[keys.EXTERIOR])
            ext2 = np.asarray(observation[keys.EXTERIOR_2])
            swapped, margin, is_low_conf = self._camera_voter.observe(ext1, ext2)
            if not self._camera_reported:
                self._camera_reported = True
                if self._stats is not None:
                    self._stats.record_camera_order(swapped, low_conf=is_low_conf)
            elif self._camera_voter.low_confidence_flagged:
                logger.debug('Camera voter still sampling (low confidence margin=%+.3f)', margin)
            if swapped:
                observation = dict(observation)
                observation[keys.EXTERIOR], observation[keys.EXTERIOR_2] = (
                    observation[keys.EXTERIOR_2],
                    observation[keys.EXTERIOR],
                )
                prepped = observation.get('_prepped_tensors')
                if prepped is not None:
                    prepped = dict(prepped)
                    prepped[keys.EXTERIOR], prepped[keys.EXTERIOR_2] = (
                        prepped[keys.EXTERIOR_2],
                        prepped[keys.EXTERIOR],
                    )
                    observation['_prepped_tensors'] = prepped
        t0 = time.perf_counter()
        queue_wait_s = max(0.0, t0 - req_enter_s) if req_enter_s is not None else 0.0
        result = self._policy.predict(observation, committed, seed=self._queries + 1)
        infer_s = time.perf_counter() - t0
        self._recent_infer_s.append(infer_s)
        if self._smoother is not None and isinstance(observation, dict):
            q_obs = np.asarray(observation[keys.JOINT_POSITION], dtype=np.float32)
            if q_obs.ndim == 2:
                q_obs = q_obs[-1]
            g_obs = float(np.asarray(observation[keys.GRIPPER_POSITION], dtype=np.float32).reshape(-1)[-1])
            # rc4.2: use THIS call's actual (queue_wait + infer + RTT margin), never max(last 5)
            # so a transient cloud queue spike cannot poison subsequent fast calls.
            rtt_margin_s = float(os.environ.get('FLUX_SPLICE_RTT_MARGIN_SEC', '0.03'))
            delay_est = (queue_wait_s + infer_s + rtt_margin_s) if self._queries > 0 else 0.0
            skip_ticks = math.ceil(delay_est / self._smoother.dt) if delay_est > 0.0 else 0
            result = self._smoother.process(
                result, q_obs, g_obs, skip_ticks=skip_ticks, remaining_actions=remaining_actions
            )
        if self._stats is not None:
            self._stats.record_infer(infer_s * 1000.0)
        self._queries += 1
        return {keys.ACTION: result}


class Flux3Model(Model):
    """Shared stateless DROID weights; each session owns its latency history and random sequence."""

    def __init__(
        self,
        policy: Any,
        *,
        metadata: dict,
        image_mappings: dict[str, str],
        rtc: dict[str, float] | None,
        warmup_calls: int = 3,
        early_splice: bool = False,
        early_splice_max_sec: float = 0.65,
        auto_camera_order: bool = False,
        enable_splice_smoother: bool = True,
        splice_blend_steps: int = 5,
        stats: _CompactLatencyLogger | None = None,
    ):
        self._policy = policy
        self._warmup_calls = max(1, int(warmup_calls))
        self._auto_camera_order = bool(auto_camera_order)
        self._enable_splice_smoother = bool(enable_splice_smoother)
        self._splice_blend_steps = int(splice_blend_steps)
        self._stats = stats
        super().__init__(
            parameters={
                'horizon_sec': None,
                'image_mappings': image_mappings,
                'compress_images': True,
                'jpeg_quality': 90,
                'early_splice': bool(early_splice),
                'early_splice_max_sec': float(early_splice_max_sec),
                keys.RTC.FIELD: rtc,
            },
            metadata={**metadata, keys.ACTION_FPS: policy.config.fps},
        )
        self.prepare_session(self.parameters)

    def _validate_rtc(self, rtc: dict, horizon: float | None) -> None:
        if self.parameters[keys.RTC.FIELD] is None:
            raise ValueError('Launch droid_rtc or droid_3cam_rtc to enable warmed RTC sessions')
        cfg = self._policy.config
        if not isinstance(rtc, dict) or set(rtc) != {keys.RTC.CALL_AFTER_SEC, keys.RTC.MAX_DELAY_SEC}:
            raise ValueError('rtc requires call_after_sec and max_delay_sec')
        for name, value in rtc.items():
            if type(value) not in (int, float) or not 0 < value < math.inf:
                raise ValueError(f'rtc.{name} must be finite and positive')
        if math.ceil(_action_position(rtc[keys.RTC.MAX_DELAY_SEC], cfg.fps)) > cfg.rtc_max_prefix:
            raise ValueError('rtc.max_delay_sec exceeds the checkpoint RTC prefix capacity')
        if rtc[keys.RTC.CALL_AFTER_SEC] >= cfg.chunk_size / cfg.fps:
            raise ValueError('rtc.call_after_sec must leave actions available for overlap')
        if horizon is not None:
            raise ValueError('RTC uses call_after_sec; set horizon_sec=None')

    def prepare_session(self, params: dict[str, Any]) -> Flux3Session:
        horizon = params['horizon_sec']
        if horizon is not None and (type(horizon) not in (int, float) or not 0 < horizon < math.inf):
            raise ValueError('horizon_sec must be finite and positive')
        mappings = params['image_mappings']
        if (
            not isinstance(mappings, dict)
            or set(mappings) != set(keys.CAMERAS)
            or any(not isinstance(source, str) or not source for source in mappings.values())
        ):
            raise ValueError('image_mappings must name all three DROID views')
        check_int_range(params['jpeg_quality'], 0, 100, 'jpeg_quality')
        if type(params['compress_images']) is not bool:
            raise ValueError('compress_images must be a boolean')
        if type(params['early_splice']) is not bool:
            raise ValueError('early_splice must be a boolean')
        if type(params['early_splice_max_sec']) not in (int, float) or not 0 < params['early_splice_max_sec'] < math.inf:
            raise ValueError('early_splice_max_sec must be finite and positive')
        rtc = params[keys.RTC.FIELD]
        if rtc is not None:
            self._validate_rtc(rtc, horizon)
        return Flux3Session(
            self._policy,
            recipe.client_stack(
                fps=self._policy.config.fps,
                plan_prefix_for_smoother=self._enable_splice_smoother,
                **params,
            ),
            rtc=rtc,
            stats=self._stats,
            auto_camera_order=self._auto_camera_order,
            enable_splice_smoother=self._enable_splice_smoother,
            splice_blend_steps=self._splice_blend_steps,
        )

    def close(self) -> None:
        self._policy.close()

    def warmup(self) -> None:
        """Compile and capture CUDA graphs across multiple warmup calls before binding listeners."""
        import torch  # noqa: PLC0415

        logger.info('Warming FLUX 3 Action (%d calls) before binding listeners', self._warmup_calls)
        width, height = keys.VIEW_SIZE
        prompts = ('Pick up the object.', 'Put the cup on the plate.', 'Pick up the object.')
        last_actions = None
        for idx in range(self._warmup_calls):
            observation = {name: np.zeros((height, width, 3), np.uint8) for name in keys.CAMERAS}
            observation.update({
                keys.JOINT_POSITION: np.zeros(7, dtype=np.float32),
                keys.GRIPPER_POSITION: np.zeros(1, dtype=np.float32),
                keys.PROMPT: prompts[idx % len(prompts)],
            })
            t0 = time.perf_counter()
            last_actions = self._policy.predict(observation, None, seed=idx)
            logger.info('Warmup call %d/%d finished in %.2fs', idx + 1, self._warmup_calls, time.perf_counter() - t0)

        if self.parameters[keys.RTC.FIELD] is not None and last_actions is not None:
            observation[keys.PROMPT] = prompts[0]
            self._policy.predict(observation, last_actions[: self._policy.config.rtc_max_prefix].copy(), seed=0)

        self._policy.reset_caches()
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / (1024 * 1024)
            reserved = torch.cuda.memory_reserved() / (1024 * 1024)
            peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
            logger.info('Warmup complete | VRAM alloc=%.0f MiB reserved=%.0f MiB peak=%.0f MiB', alloc, reserved, peak)


def load_model(
    checkpoint: str,
    revision: str | None,
    subfolder: str | None,
    *,
    image_mappings: dict[str, str],
    rtc: dict[str, float] | None,
    device: str = 'cuda',
    compile_dit: bool = True,
    text_encoder_mode: str = 'gpu',
    text_fixed_length: int = 80,
    warmup_calls: int = 3,
    early_splice: bool = False,
    early_splice_max_sec: float = 0.65,
    swap_shoulders: bool = False,
    auto_camera_order: bool = False,
    enable_splice_smoother: bool = True,
    splice_blend_steps: int = 5,
    stats: _CompactLatencyLogger | None = None,
) -> Flux3Model:
    from .native import Policy  # noqa: PLC0415

    policy = Policy(
        checkpoint,
        revision,
        subfolder,
        device=device,
        compile_dit=compile_dit,
        text_encoder_mode=text_encoder_mode,
        text_fixed_length=text_fixed_length,
        rtc=rtc is not None,
    )
    try:
        model = Flux3Model(
            policy,
            image_mappings=image_mappings,
            rtc=rtc,
            warmup_calls=warmup_calls,
            early_splice=early_splice,
            early_splice_max_sec=early_splice_max_sec,
            auto_camera_order=auto_camera_order and not swap_shoulders,
            enable_splice_smoother=enable_splice_smoother,
            splice_blend_steps=splice_blend_steps,
            stats=stats,
            metadata={
                keys.TYPE: 'flux3_action',
                keys.CHECKPOINT_ID: checkpoint,
                'revision': revision,
                'subfolder': subfolder,
                'text_encoder_mode': text_encoder_mode,
                'text_fixed_length': text_fixed_length,
                'swap_shoulders': swap_shoulders,
                'auto_camera_order': auto_camera_order and not swap_shoulders,
                'early_splice': early_splice,
                'early_splice_max_sec': early_splice_max_sec,
                'splice_smoother': enable_splice_smoother,
                'splice_blend_steps': splice_blend_steps,
            },
        )
        logger.info(
            'Serving config: image_mappings=%s | swap_shoulders=%s | auto_camera_order=%s | early_splice=%s (max_sec=%.2f) | splice_smoother=%s (blend=%d)',
            image_mappings,
            swap_shoulders,
            auto_camera_order and not swap_shoulders,
            early_splice,
            early_splice_max_sec,
            enable_splice_smoother,
            splice_blend_steps,
        )
        model.warmup()
        return model
    except BaseException:
        policy.close()
        raise


@cfn.config(
    checkpoint='black-forest-labs/flux-3-action-droid',
    revision=None,
    subfolder=None,
    image_mappings=recipe.droid_cameras(),
    rtc=None,
    device='cuda',
    compile_dit=True,
    text_encoder_mode='gpu',
    text_fixed_length=80,
    warmup_calls=3,
    early_splice=True,
    early_splice_max_sec=0.65,
    swap_shoulders=False,
    auto_camera_order=True,
    enable_splice_smoother=True,
    splice_blend_steps=5,
    host='0.0.0.0',
    port=8000,
)
def serve(
    checkpoint: str,
    revision: str | None,
    subfolder: str | None,
    image_mappings: dict[str, str],
    rtc: dict[str, float] | None,
    device: str,
    compile_dit: bool,
    text_encoder_mode: str,
    text_fixed_length: int,
    warmup_calls: int,
    early_splice: bool,
    early_splice_max_sec: float,
    swap_shoulders: bool,
    auto_camera_order: bool,
    enable_splice_smoother: bool,
    splice_blend_steps: int,
    host: str,
    port: int,
):
    stats = _CompactLatencyLogger(
        every_calls=int(os.environ.get('FLUX_LOG_EVERY_CALLS', '50')),
        every_sec=float(os.environ.get('FLUX_LOG_EVERY_SEC', '30.0')),
    )
    server = _CompactModelServer(
        partial(
            load_model,
            checkpoint,
            revision,
            subfolder,
            image_mappings=image_mappings,
            rtc=rtc,
            device=device,
            compile_dit=compile_dit,
            text_encoder_mode=text_encoder_mode,
            text_fixed_length=text_fixed_length,
            warmup_calls=warmup_calls,
            early_splice=early_splice,
            early_splice_max_sec=early_splice_max_sec,
            swap_shoulders=swap_shoulders,
            auto_camera_order=auto_camera_order,
            enable_splice_smoother=enable_splice_smoother,
            splice_blend_steps=splice_blend_steps,
            stats=stats,
        ),
        stats=stats,
        cpu_prep_pipeline=_env_flag('FLUX_CPU_PREP_PIPELINE', default=False),
        auth_token=os.environ.get(keys.AUTH_TOKEN_ENV),
    )
    server.serve([WebsocketWire(ServedHostPort(host, port))])


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def main() -> None:
    swap_shoulders = _env_flag(keys.SWAP_SHOULDERS_ENV, default=False)
    auto_camera_order = _env_flag(keys.AUTO_CAMERA_ORDER_ENV, default=True)
    early_splice = _env_flag(keys.EARLY_SPLICE_ENV, default=True)
    early_splice_max_sec = float(os.environ.get(keys.EARLY_SPLICE_MAX_SEC_ENV, '0.65'))
    enable_splice_smoother = _env_flag(keys.SPLICE_SMOOTHER_ENV, default=True)
    splice_blend_steps = int(os.environ.get(keys.SPLICE_BLEND_STEPS_ENV, '5'))
    droid = serve.override(
        checkpoint=os.environ.get(keys.MODEL_SOURCE_ENV, 'black-forest-labs/flux-3-action-droid'),
        revision=os.environ.get(keys.MODEL_REVISION_ENV),
        subfolder=os.environ.get(keys.MODEL_SUBFOLDER_ENV),
        image_mappings=recipe.droid_cameras(three_cameras=False, swap_shoulders=swap_shoulders),
        text_encoder_mode=os.environ.get(keys.TEXT_ENCODER_MODE_ENV, 'gpu'),
        text_fixed_length=int(os.environ.get(keys.TEXT_FIXED_LENGTH_ENV, '80')),
        warmup_calls=int(os.environ.get(keys.WARMUP_CALLS_ENV, '3')),
        early_splice=early_splice,
        early_splice_max_sec=early_splice_max_sec,
        swap_shoulders=swap_shoulders,
        auto_camera_order=auto_camera_order,
        enable_splice_smoother=enable_splice_smoother,
        splice_blend_steps=splice_blend_steps,
    )
    three_cameras = droid.override(
        image_mappings=recipe.droid_cameras(three_cameras=True, swap_shoulders=swap_shoulders)
    )
    rtc = {keys.RTC.CALL_AFTER_SEC: 0.5, keys.RTC.MAX_DELAY_SEC: 1.0}
    logging.basicConfig(level=logging.INFO)
    cfn.cli({
        'droid': droid,
        'droid_3cam': three_cameras,
        'droid_rtc': droid.override(rtc=rtc),
        'droid_3cam_rtc': three_cameras.override(rtc=rtc),
    })


if __name__ == '__main__':
    main()
