# Overnight Plan: FLUX 3 Action DROID Policy Image

**Created:** 2026-12-06  
**Workspace:** `c:\dev\PhAIL\phail-competition\`  
**Progress Tracker:** [PROGRESS.md](PROGRESS.md)  
**Final Report:** `RESULTS.md` (written upon completion or blocker stop)

---

## Goal
Build a self-contained, offline-capable `linux/amd64` Docker image serving **FLUX 3 Action DROID** (`variants/sd-fp8r` 1-step primary; `variants/gd-fp8r` 4-step Plan B) that passes the strict local competition gate, then measure its **strict MolmoSpaces** (`molmo.franka_pick_mini_strict`) score against an apples-to-apples **GR00T N1.7** strict baseline.

## Hard Rules (Non-Negotiable)
1. **NO cloud submissions:** Never run `positronic eval run` against the cloud platform (never pass `--policy=docker://...` or omit `--policy=.remote`). Local MolmoSpaces evals strictly use `--policy=.remote --policy.address.host=localhost`.
2. **NO distillation / cross-model training:** Never use FLUX weights or outputs to train or improve any other model (FLUX Kommunity License v1.0 §4.b).
3. **Preserve baseline artifacts:** Never modify or overwrite `evals/baseline/` or `positro/gr00t-n17-droid-rtc:latest`.
4. **No secrets in images, git, or chat:** Pass `~/.hf_token` only via Docker BuildKit `--secret id=hf_token,src=$HOME/.hf_token`.
5. **3-failure stop rule:** If any step fails 3 times in the same way, stop that path, record the blocker in `PROGRESS.md`, try Plan B (`gd-fp8r` or documented mitigation) if applicable, otherwise stop and report.

---

## Local Gate (All 5 Must Pass)
1. **Offline readiness:** Passes `POST /api/v1/keepalive` (HTTP 200, valid JSON, bound `0.0.0.0:8000`) within **30 min (`1,800 s`)** under `--network=none`, `--cap-drop ALL`, `--security-opt no-new-privileges`, `--gpus device=0`, zero DNS/offline errors.
2. **VRAM ceiling:** Peak GPU VRAM **< 24,192 MiB** across warmup and 12× concurrent sessions (including 12 distinct uncached task prompts).
3. **Latency margin:** Max per-call wall latency **< 3.0 s** locally across 12 concurrent sessions × 2 waves (providing ≥5× margin for the evaluator's 25%-compute `1g.24gb` MIG slice under its 15 s hard limit).
4. **Zero runtime crashes or recompiles:** Container logs (`TORCH_LOGS="recompiles"`) show zero `torch.compile` recompiles and zero errors after keepalive readiness across all 12 distinct varied-length prompts.
5. **Image limits:** **< 50 GB compressed**, **< 55 GB unpacked** (4 KiB block-rounded), and **< 3,300,000 files**.

---

## Architecture Decisions (From Pre-Build Code Review)
- **Model package:** Start with `black-forest-labs/flux-3-action-droid` subfolder `variants/sd-fp8r` (1-step prequantized rowwise FP8). Keep `variants/gd-fp8r` (4-step FP8r) as Plan B / secondary comparison.
- **Zero-spike CPU text encoder (primary):** Instead of BFL's `--offload-text-encoder` (which moves 8.9 GB `Qwen3-VL-4B` onto CUDA on every cache miss, spiking peak VRAM to ~21–23.5 GB), keep `Qwen3-VL-4B` permanently on **CPU** (container has 14 CPU cores & 150 GiB RAM), transfer only the ~3.3 MB `(1, L, 20480)` bf16 context tensor to GPU, and rely on `FluxActionPolicy._ctx_cache` + `_prepared_text_cache` for per-prompt reuse across all 12 sessions. Fall back to GPU offload only if CPU prompt encoding blows the latency gate.
- **Zero-recompile prompt bucketing:** `FP8RInferenceDiT.compile_hot()` uses static-shape CUDA graphs (`dynamic=False`). Enforce fixed token length `fixed_length=80` (with safe truncation only above 80 tokens; all competition tasks are <40 tokens including chat template) and warm up that exact shape before binding listeners so no unseen prompt length can ever trigger a mid-eval Inductor/CUDA-graph recompile.
- **Transport & metadata:** Keep Positronic's default `compress_images=True, jpeg_quality=90`. Do **not** declare `ee_frames` (FLUX reads only `robot_state.q` + `grip` and outputs `absolute_joints_action`, never `ee_pose`/Cartesian).
- **License compliance inside image:** Copy `/opt/flux3_action/LICENSE.md` and `/opt/flux3_action/NOTICE` (per FLUX Kommunity License v1.0 §3.a–3.c) into the container.
- **Camera mode comparison:** Build one image supporting both `droid` (2-cam, default) and `droid_3cam` (3-cam) via CMD override, and measure both on `molmo.franka_pick_mini_strict`.

---

## Ordered Execution Steps
| Step | Needs HF Token? | Action | Verification / Artifact |
|---|---|---|---|
| **0** | No | Write `PLAN.md`, initialize `PROGRESS.md`, upgrade `scripts/bench_concurrency.py` (12 distinct varied-length prompts) and `scripts/test_local.sh` (`TORCH_LOGS=recompiles` post-ready check). | Files updated, syntax verified. |
| **1** | No | Run **GR00T N1.7** strict baseline (`molmo.franka_pick_mini_strict`, 20 eps) into `evals/baseline_strict/` (untouching `evals/baseline/`). | `evals/baseline_strict/summary.json` |
| **2** | No | Create custom serving package & Dockerfile in `policies/flux3-action/` (CPU-pinned text encoder, fixed prompt length `80`, BuildKit secret weight stages, `sd-fp8r`/`gd-fp8r` build-arg) + `scripts/check_image_limits.sh`. | Dockerfile & Python module linted. |
| **3** | **Yes (`~/.hf_token`)** | Verify gated HF repo access & exact file listing for `variants/sd-fp8r` (and `variants/gd-fp8r`). Download weights via resumable HF cache / BuildKit stages and build `phail/flux3-action:sd-fp8r`. | Image built; `check_image_limits.sh` PASS (<50 GB / <55 GB / <3.3M files). |
| **4** | Yes (built image) | Run **Offline Start Test** (`--network=none`, keepalive ≤30 min, zero DNS errors, VRAM <24,192 MiB). | Stage 1 PASS logged to `evals/flux3_sd_fp8r/`. |
| **5** | Yes (built image) | Run **12× Concurrent Session Gate** (`MAX_LATENCY_S=3.0`, `MAX_VRAM_MIB=24192`, 12 distinct varied-length prompts × 2 waves, `TORCH_LOGS=recompiles`). Iterate fixes if needed (up to 3 attempts per failure mode). | `evals/flux3_sd_fp8r/test_local_summary.json` ALL PASS. |
| **6** | Yes (gate passed) | Run local **`molmo.franka_pick_mini_strict`** on `phail/flux3-action:sd-fp8r` in both `droid` (2-cam) and `droid_3cam` (3-cam) modes. | `evals/flux3_sd_fp8r_droid/summary.json` & `evals/flux3_sd_fp8r_3cam/summary.json`. |
| **7** | Optional / Plan B | If `sd-fp8r` fails accuracy or time permits, build & measure `variants/gd-fp8r` (4-step) VRAM/latency (and strict MolmoSpaces if viable). | `evals/flux3_gd_fp8r/` (if run). |
| **8** | All done / Blocked | Write final `RESULTS.md` with comparison table, blockers, and handoff review summary. | `RESULTS.md` complete. |

---

## Kernel Plan (Deferred — Do Not Start Without Explicit OK)
> **Status:** Planned / parked. Do not start until the load test finishes and the user approves.

- **Trigger:** Activate only if **projected/measured cloud worst-case call exceeds `10.0 s`**, OR **projected cloud arm-wait exceeds `10%` at 12 sessions** after the early-request scheduler (`FLUX_EARLY_SPLICE=1`).
- **Target 0 (Cheap First Step — CPU/GPU Pipelining):** Decode and preprocess the next request's images on CPU threads while the GPU runs the current call. Measure per-call latency and queue-wait savings under the 12-session load test before touching GPU kernels.
- **Target 1:** **FP8 attention** (currently `~56.8 ms`, **24.0%** of the `236.8 ms` compiled `FP8RInferenceDiT` step across 38 attention calls at `L = 3,173`).
- **Target 2:** **Fuse norm + activation + FP8 quantize ops** (currently `~18.8 ms`, **~8%** of the DiT step across Triton reduction/pointwise kernels).
- **Shipping rule:** Every optimization or custom kernel must **match current `FP8RInferenceDiT` outputs within numerical tolerance** (verified on recorded fixtures/inputs) **and pass the full 12× concurrency gate** (VRAM `< 24,192 MiB`, latency ceiling, `0` runtime recompiles) before shipping.

---

## Automatic Left/Right Shoulder Camera Detector Design (Step 4)

- **Problem:** Cloud and MolmoSpaces evaluations flip an unseeded 50/50 coin (`molmo.py:162`) for `exterior_sides` (`['left', 'right']` vs `['right', 'left']`). FLUX 3 Action DROID expects canonical `[wrist, left, right]`; inverted 3-cam order dropped strict accuracy 2.5× (`0.250` → `0.100`).
- **Algorithm (`policies/flux3-action/serving/camera_detector.py`):**
  1. Runs **once per `Flux3Session`** on call 0 (`self._queries == 0`) on `(ext1, ext2)` uint8 RGB frames (`360×640×3`), caching `self._swap_detected: bool` for the rest of the session (zero overhead on calls 1..N; zero cross-session state).
  2. **2-cam safety guard:** If `ext1` and `ext2` are identical or subsampled `MAD < 2.0`, returns `(False, 0.0)` (no-op).
  3. **Pairwise geometric score:** On the lower half (`y >= H/2`) of each frame, masks bright neutral Franka robot pixels (`cmax > 153` and `(cmax - cmin)/cmax < 0.12`) and computes their horizontal centroid `x ∈ [-1, +1]`.
  4. **Decision:** In canonical `[left, right]` DROID geometry, the left-shoulder camera sees the white Franka base/lower arm on the right (`x > 0`), and the right-shoulder camera sees it on the left (`x < 0`). Thus `margin = x(ext1) - x(ext2) > 0` → canonical; `margin < 0` → swapped (swap `ext1 ↔ ext2` on every call in this session).
- **Cost & Verification:** `< 0.5 ms` CPU once per session, `0` VRAM, `0` extra weights. Offline accuracy on all 120 recorded episodes across 6 runs: **100.0% (40/40 on `['left','right']`, 80/80 on `['right','left']`, median margin `±1.117`)**. Verified live with BOTH camera orders in Steps 4b and 7.

---

## Real-Robot Smoke-Test Plan (Prepared — DO NOT FILE WITHOUT USER OK)
> **Trigger:** Run immediately after `rc3`'s first competition submission (before real-robot queues saturate near Dec 12 and before short-lived credits expire).

- **Target hardware:** Real Franka FR3 station via Positronic image endpoint.
- **Parameters:** `cap_per_episode_sec = 120`, **`2` episodes** (minimal credit burn to verify live real-robot connectivity, camera-detector margin/fallback on the real station, FR3 velocity/accel smoothness with zero `libfranka` safety aborts, and compact server logs).
- **Pre-flight before filing:**
  1. Tag exact git commit (`git tag submit-<rc>-<date>`) and record exact Docker image `RepoDigest` in `DECISIONS.md`.
  2. Confirm `rc3` passed all Step 7 gates, FR3 joint limits, and 40-ep strict score ≥ `rc2`.
  3. Wait for explicit user approval before running any cloud / real-robot command.
- **Post-run analysis:** Parse intermediate stage labels (`reach`, `contact`, `control`), prefer post-hoc labeler verdicts over live operator labels, and flag any operator-only or missing-label episodes.

