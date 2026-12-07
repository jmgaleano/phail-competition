# Nebius × Positronic Physical AI Competition — Technical Spec Summary

> **Snapshot Date:** 2026-12-06  
> **Sources:** `reference/positronic/docs/{nebius-competition.md,submit-a-policy-image.md,connect-your-model.md,local-molmospaces-eval.md}`, `reference/positronic/positronic/offboard/README.md`, `reference/positronic/model_server/README.md`, `reference/positronic/docker/{Dockerfile.serve-pi05-droid,Dockerfile.serve-gr00t-n17-droid,test_policy_image.sh}`, `reference/positronic/client/platform_client/policy_container.py`, and `https://competition.phail.ai/{rules,start}`.

---

## 1. Competition Rules & Operational Constraints

- **Hard Deadline:** **December 13, 2026 at 23:59 UTC** (submissions sent before close count even if scored after).
- **Final Entry Selection Rule:** Your **last scored Stage-2 submission** sent before close is your final entry — **NOT** your highest-scoring submission. Failed submissions do not replace it. The exact submitted digest is re-run on unseen tasks in both simulators to pick up to 10 finalists (must beat best baseline; min 3 teams), and the **same digest** runs on the real Franka FR3 robot in the finale (Dec 15–17, 2026; 2-minute capped success rate). Keep the submitted image available in the registry until winners are announced (Dec 18).
- **Active Stage-2 Eval:** `competition.sim_stage_2_v5` (default when `--eval` is omitted). Total = mean of MolmoSpaces (`strict_v1` for standard tasks + lab task checks) and RoboLab mean episode score.
- **Submission Cap:** **3 submissions/day** (effective Dec 4, 2026 12:10 UTC; resets 00:00 UTC). Caller-fault failures (`image_unpullable`, `image_too_large`, `policy_setup_crash`, `policy_inference_crash`, `policy_oom`, `latency_budget_exceeded`, `wall_clock_exceeded`, `invalid_flags`) **count** against quota. Platform faults (`quota_exceeded`, `provision_wedged`, `runner_unresponsive`, `internal_error`) are refunded.
- **Observation Trap (Shoulder Cameras):** Each call supplies `image.wrist`, `image.exterior`, and `image.exterior_2`. The assignment of the two shoulder cameras to `image.exterior` vs `image.exterior_2` is **randomized per run** with no left/right label.
- **Embodiment Descriptor Trap:** Since Dec 2, 2026, both MolmoSpaces and RoboLab send `descriptor = ""` (matching the real DROID rig).
- **Thinking Time Counts:** The simulation clock advances while your policy computes (including local client stack time and request transfer time).

---

## 2. Target Runtime & Container Limits (`policy_container.py`)

| Resource / Contract | Enforced Limit | Notes |
|---|---|---|
| Architecture | `linux/amd64` | Build with `--platform linux/amd64 --provenance=false --sbom=false`; submit pinned by `@sha256:<digest>` |
| Port / Bind Address | `0.0.0.0:8000` (`POLICY_PORT`) | Binding only `127.0.0.1` fails with `policy_setup_crash` |
| Start Command | No arguments (`ENTRYPOINT`/`CMD`) | Platform passes no CLI flags and no secrets |
| Environment Variable | `AUTH_TOKEN` only (`AUTH_TOKEN_ENV`) | Must accept `Authorization: Bearer $AUTH_TOKEN` (or ignore auth); refusing the run token causes `policy_setup_crash` |
| Network | **None** (warmup + runtime) | All weights, tokenizers, and packages must be baked in |
| GPU Slice | `1g.24gb` MIG on NVIDIA RTX PRO 6000 | **24,192 MiB VRAM** (`VRAM_MIB`), 25% compute, Blackwell **`sm_120`** (requires CUDA 12.8+ / `cu128` kernels; serve in `bf16` or lower). `min_vram_gb > 25` is refused in competition plans. |
| Concurrency | Up to **12 simultaneous WebSocket sessions** per container copy | Mix of MolmoSpaces & RoboLab episodes; platform may also run multiple container copies (in-memory state is per-copy only). `max_concurrent_sessions` cannot be lowered in competition plans. |
| CPU / RAM / PIDs | 14 CPUs (throttled), **150 GiB RAM (no swap, OOM-killed)**, 4,096 PIDs | `--cap-drop ALL --security-opt no-new-privileges` |
| Image Size & Files | **≤ 50 GB compressed** (config + layers), **≤ 55 GB unpacked** (4 KiB block-rounded per layer entry), **≤ 3,300,000 files** | Image store is 120 GiB ext4 (leaving ~14.5 GB writable layer when at budget) |
| Disk & Network I/O | Read 500 MiB/s (2k IOPS), Write 100 MiB/s (1k IOPS); Send 500 Mbit/s (5 MiB burst) | Logs capped at 200 MiB on disk; last **4 MiB** returned as `policy_log` |
| Warmup Deadline | **1,800 s (30 min)** from end of image pull to first valid `keepalive` | Model load + warmup MUST complete before binding port 8000 (image pull has its own 30 min platform budget) |
| Inference Timeout | **15 seconds hard limit per call** | Measured from **before** simulator sends observation until full answer arrives (since Nov 27). **1 late call aborts the entire submission** (counts against quota). |
| Session Start Total | **20 minutes cumulative** per simulator | Keep `prepare_session` / handshake instantaneous |

---

## 3. Positronic Policy API Contract

### 3.1 Endpoints & Auth
- **Readiness / Keepalive:** `POST /api/v1/keepalive` on port `8000`
  - Header: `Authorization: Bearer <AUTH_TOKEN>` (when `AUTH_TOKEN` is set)
  - Required Response: HTTP `200` with JSON `{"alive_seconds": <int | null>}` (≤ 16,384 bytes). Any other 200 body fails the run.
  - Bind port 8000 **only after** model weights are loaded and warmed up.
- **Inference Session:** WebSocket at `ws://<host>:8000/api/v1/session` (optional query params parsed as JSON literals; gRPC is also supported on a separate port for non-default wires, but platform image runs use WebSocket on port 8000).
  - Header: `Authorization: Bearer <AUTH_TOKEN>`
  - Optional header: `positronic-session-purpose: warm-up`
  - Wire encoding: **msgpack** frames with custom NumPy (`b"__ndarray__"`) and JPEG (`b"__jpeg__"`) envelopes.

### 3.2 Session Lifecycle (Protocol v2 vs Protocol v3)
Two server frameworks exist in Positronic:
- **Protocol v2 (`positronic.offboard.server.PolicyServer`)**: Legacy/full Positronic server (used by `pi05-droid`, `molmoact2-droid`, `lerobot`). Supports optional server-side codec, sends `compress_images: true` by default in `meta`, and decodes `robot_command` objects/mappings.
- **Protocol v3 (`positronic_model_server.server.ModelServer`)**: Lightweight standalone wrapper (used by `gr00t-n17-droid`, `gr00t-n17-droid-rtc`, `dreamzero`). Runs inside the model's own venv without full `positronic` deps; sends raw/native model outputs and relies entirely on the declared **client local stack** (including `encode_images` for JPEG) to transform observations and decode actions.

**Handshake (`Server → Client`):**
Optional `{"status": "loading" | "waiting", "message": "..."}` messages (30 s per-message client timeout), followed by:
```json
{
  "status": "ready",
  "protocol_version": 2,
  "session_id": "<server-issued-id>",
  "max_in_flight": 1,
  "meta": {
    "type": "<model_type>",
    "checkpoint_id": "<id>",
    "action_fps": 15.0,
    "action_horizon_sec": 1.0,
    "compress_images": true,
    "ee_frames": {
      "robot_state.ee_pose": {"site": "gripper"},
      "robot_command.pose": {"site": "gripper"}
    },
    "local_stack": { "seq": [ ... ] },
    "positronic_version": "0.4.13"
  }
}
```
*(In v3, `local_stack` / pipeline description is declared via `Session(description, ...)`, `meta` includes `session_params`, `effective_params`, `model_server_version`, and JPEG compression is declared explicitly via `component("encode_images", quality=90)`.)*

**Inference Request (`Client → Server`):**
```json
{
  "session_id": "<server-issued-id>",
  "observation": {
    "robot_state.ee_pose": "<float32 (7,): x,y,z, qw,qx,qy,qz (wxyz)>",
    "robot_state.q": "<float32 (7,): joint positions rad>",
    "robot_state.dq": "<float32 (7,): joint velocities rad/s>",
    "robot_state.ee_wrench": "<float32 (6,): fx,fy,fz, tx,ty,tz (optional)>",
    "robot_state.status": "<int: 0=avail, 1=busy, 2=moving/avail, 3=error>",
    "grip": "<float32 scalar in [0, 1]: 0=open, 1=closed (~0.90 fully closed in lab tasks)>",
    "image.wrist": "<uint8 (H, W, 3) RGB>",
    "image.exterior": "<uint8 (H, W, 3) RGB — randomized shoulder cam>",
    "image.exterior_2": "<uint8 (H, W, 3) RGB — randomized shoulder cam>",
    "task": "<str language instruction>",
    "descriptor": "<str, empty string '' in stage 2 sims & real DROID>"
  }
}
```
- **Keys are flat strings** (literal dots, not nested dicts).
- **Mandatory `ee_frames` rule:** If the server reads `robot_state.ee_pose` or outputs Cartesian commands, it **MUST** declare `ee_frames` in metadata (or use `ChangeEEFrame` in `local_stack`) with `site: "gripper"`. Otherwise `robot_state.ee_pose` is omitted (`KeyError`) and Cartesian commands raise `PolicyCommandError`. Joint-only servers need no `ee_frames`.
- **Mandatory JPEG compression recommendation:** Raw 3×640×360 RGB frames ≈ 2 MB/call (adds 1.2–4.6 s over real-robot internet and eats into the 15 s budget). JPEG q=90 ≈ 0.1 MB (~0.09 s).
  - `PolicyDeployment` (v2): keep default `compress_images=True`.
  - Custom v2 server: set `"compress_images": true` and decode `{b"__jpeg__": True, b"frames": [...], b"ndim": 3|4}`.
  - `ModelServer` (v3): end the declared client stack with `component("encode_images", quality=90)`.

**Inference Response (`Server → Client`):**
- **Protocol v2:** `{"result": [{"robot_command": <cmd>, "target_grip": <float in [0,1]>}, ...]}` (plus optional `"usage"` and `"timing": {"infer_ms": ...}`).
  - Valid `robot_command` wire types:
    - `{"type": "cartesian_pos", "pose": [x,y,z, r00..r22]}` (translation + row-major 3×3 rotation)
    - `{"type": "joint_pos", "positions": [7 floats]}`
    - `{"type": "joint_delta", "velocities": [7 floats]}` (holds target until next command since Nov 26)
    - `{"type": "cartesian_delta", "delta": [...], "frame": [...]}`
    - Optional `mode`: `{"type": "position_control", "stiffness": [...]}` or `{"type": "impedance", ...}`
- **Protocol v3:** `{"result": <native model output>}` decoded into commands by the client `local_stack`.
- **Error:** `{"error": "<message>"}` (keeps session open on inference error; malformed request closes session).
- **Concurrency & State:** All `ModelServer` operations serialize onto one worker thread while the asyncio loop continues answering keepalive. Stateful models MUST key episode state by `session_id` and free it in `end_session(session_id)` / `Session.close()`.

**End Session (`Client ↔ Server`):**
- Client sends `{"session_id": "<id>", "end_session": true}`.
- Server cleans up session state and replies with the same payload.

---

## 4. Local Stack Declaration

The server declares a **client-side processing pipeline** (`local_stack`) executed inside Positronic's harness next to the simulator/robot. Custom client code cannot run; only registered components from `positronic.policy.spec.COMPONENTS` are allowed.

### Protocol v2 (`PolicyDeployment`)
```python
from positronic.drivers.roboarm.models import GRIPPER_SITE, EEFrame
from positronic.offboard.spec import PolicyDeployment
from positronic.policy.codecs import ChangeEEFrame, ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule, TrajectoryPlayer
from positronic.policy.sequential import Sequential

deployment = PolicyDeployment(
    local=Sequential(
        ChangeEEFrame(EEFrame(site=GRIPPER_SITE)),  # omit if joint-only
        TrajectoryPlayer(replan_on_error=True),
        ChunkedSchedule(fps=15, horizon_sec=1.0),
        TransformImages(224, 224, mode=ResizeMode.BOUND),
    ),
    codec=my_server_codec,       # optional server-side codec
    compress_images=True,        # default; keep True for JPEG q=90
)
```

### Protocol v3 (`positronic_model_server.spec`)
```python
from positronic_model_server.spec import component, parallel, sequence

description = sequence(
    component("trajectory_player", replan_on_error=True),
    component(
        "inference_schedule",
        fps=15.0,
        request_timing={"reference": "before_end"},
        merge={"start": "after_previous", "horizon_sec": None},
        latency_estimate=0.0,
    ),
    parallel(
        component("select_observation_fields", mapping={"joints": "robot_state.q"}),
        component("joint_position_action", joints_key="robot_command", grip_key="target_grip"),
    ),
    component("encode_images", quality=90),
)
```
- **Real-Time Chunking (RTC):** Supported in Protocol v2/v3 via `inference_schedule` / `rtc_schedule` (`positro/gr00t-n17-droid-rtc` uses `CMD ["droid_rtc"]`). The client sends remaining planned actions + `call_id` + `call_timings` (`{call_id, elapsed_sec}`), and `Session(max_in_flight=...)` controls pipelining.
- **Session Parameters:** Query params on `/api/v1/session?horizon_sec=0.5` override pipeline/model params per session (JSON literals only, no imports).

---

## 5. Reference Docker Build Patterns & Offline Traps

### Example Images Fitting 24 GB VRAM
| Image | Base | Disk (Pulled) | Est. VRAM | Notes |
|---|---|---|---|---|
| `positro/pi05-droid` | `positro/openpi-base` | ~50 GB | ~10 GB | Serves `pi05_droid_jointpos` (JAX/OpenPI); needs `libnss-myhostname` |
| `positro/gr00t-n17-droid` | `positro/gr00t-base` | ~40 GB | ~10 GB | Serves `nvidia/GR00T-N1.7-DROID` + `Cosmos-Reason2-2B` (gated HF build); needs GPU (Flash Attention 2) & ~15 GB CPU RAM to load |
| `positro/gr00t-n17-droid-rtc` | `positro/gr00t-n17-droid` | ~40 GB | ~10 GB | Same layers + `CMD ["droid_rtc"]` |
| `positro/molmoact2-droid` | `uv:python3.13-bookworm` | ~35 GB (24.4 GB compressed) | ~15 GB | Serves `allenai/MolmoAct2-DROID` (`droid_3cam` default; `-e MOLMOACT2_PIPELINE=droid` for 1 exterior cam) |

*(Note: `positro/flux3-action` and `positro/cosmos3-nano` need ~35 GB VRAM and do NOT fit the 24 GB competition slice.)*

### Build & Digest Pattern (from `Dockerfile.serve-pi05-droid`)
- Order layers least-changed to most-changed: base → OS/deps → workspace lock sync (`--no-install-workspace`) → source (`COPY --link`) → weights (`COPY --link --from=assets`).
- Keep weights/downloads in a separate build stage pinned by digest; use BuildKit `--secret` for gated HF tokens so secrets never enter image layers.
- Build & push single-manifest `linux/amd64`:
  ```bash
  docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
      -f <Dockerfile> -t docker.io/<you>/<image>:<tag> --push .
  ```
- Inspect digest and compressed size (must be ≤ 50,000,000,000 bytes):
  ```bash
  docker buildx imagetools inspect docker.io/<you>/<image>:<tag>
  docker buildx imagetools inspect --raw docker.io/<you>/<image>:<tag> \
    | jq '([.layers[].size] | add) + .config.size'
  ```
- Verify Blackwell `sm_120` kernel support before submitting:
  ```bash
  docker run --rm --gpus device=0 --entrypoint <python_bin> <image> \
    -c "import torch; print(torch.cuda.get_arch_list())"
  ```

### Three Critical Offline Traps
1. **`uv run` needs network:** Always run `uv sync --locked --python 3.13 --no-dev` at build time, invoke the synced venv interpreter directly (`/positronic/.venv/bin/python` or `/opt/gr00t-venv/bin/python`), and set `UV_OFFLINE=1 UV_NO_SYNC=1`.
2. **Hugging Face Hub checks local caches:** Always set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. For GR00T N1.7, also set `GROOT_PATCH_MISTRAL=1` (otherwise `transformers` queries Hub for Mistral tokenizer and fails/hangs).
3. **OpenPI resolves container hostname (`--network none` trap):** Under `--network none`, Docker omits the container hostname from `/etc/hosts`, causing `socket.gaierror`. Install `libnss-myhostname` (`Dockerfile.serve-pi05-droid` lines 36–37).

---

## 6. Offline Container Test & Local Evaluation Commands

### Official Offline Container Test
```bash
# On native Linux amd64 with system Docker Engine:
bash reference/positronic/docker/test_policy_image.sh --gpu <image> [arg...]
```
What it enforces:
- Creates an isolated `--internal` Docker network (zero egress), runs with `--cap-drop ALL --security-opt no-new-privileges --gpus device=0 -e AUTH_TOKEN=test`.
- Probes `POST http://<container-ip>:8000/api/v1/keepalive` with `Authorization: Bearer test` every 5 s (600 s GPU timeout / 900 s CPU timeout).
- Checks that port 8000 is not bound to `127.0.0.1` only, checks HTTP 200 and JSON `{"alive_seconds": <int|null>}`.

> **Local Windows / Docker Desktop Caveat:** `test_policy_image.sh` explicitly exits on Docker Desktop (including inside WSL2 backed by Docker Desktop) because host processes cannot route directly to `--internal` container IPs inside the Docker Desktop VM. Our local harness (`scripts/test_local.sh`) must replicate the exact checks by:
> 1. Running a `--network none` startup/crash check (catches the `/etc/hosts` hostname trap that `--internal` misses).
> 2. Running the policy container on a `--network <isolated-internal-net>` with `--cap-drop ALL --security-opt no-new-privileges --gpus device=0 -e AUTH_TOKEN=test`, and executing the `keepalive` + **12× concurrent inference benchmark** from a probe container attached to the **same `--internal` network** while monitoring host `nvidia-smi` peak VRAM (failing fast if > **24,192 MiB** or max latency > **15 s**).

### Local MolmoSpaces Practice Evals (Zero Cloud Quota Used)
```bash
export MLSPACES_ASSETS_DIR=~/molmospaces/assets
export MLSPACES_CACHE_DIR=~/molmospaces/cache
mkdir -p "$MLSPACES_ASSETS_DIR" "$MLSPACES_CACHE_DIR"

# Start policy server
docker run --rm --gpus device=0 -p 8000:8000 <image>

# Run practice eval (20 episodes, original check)
positronic eval run --eval=molmo.franka_pick_mini \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000 \
  --output_dir=./evals/baseline

# Run strict practice eval (matches Stage-2 board strict_v1 check)
positronic eval run --eval=molmo.franka_pick_mini_strict \
  --policy=.remote --policy.address.host=localhost --policy.address.port=8000 \
  --output_dir=./evals/baseline_strict

# Quick 5-episode smoke checks:
#   molmo.franka_pick_mini_smoke
#   molmo.franka_pick_mini_strict_smoke
```
> **Note:** Local evals require Linux amd64 (use WSL2 `Ubuntu-24.04` on this Windows machine) and download ~13 GB of MolmoSpaces assets + ~7 GB Python 3.11 venv on first run. Local eval waits up to 180 s per call, so always enforce the 15 s call budget separately via `scripts/test_local.sh`.

### Episode Replay Sanity Check
```bash
python -m positronic.offboard.replay_episode \
  --dataset.path=s3://PUBLIC@positronic-public/datasets/droid-3cam-pi05/v1/ \
  --policy.address.host=localhost --policy.address.port=8000 \
  --start_sec=10 --calls=1
```
