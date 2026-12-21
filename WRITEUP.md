# Serving a 6.8B FP8 Physical AI Policy Under a 24 GB MIG Slice

**Team:** `galeano1` — Nebius × Positronic Physical AI Competition (PhAIL)  
**Final Image:** `docker.io/galeano1/flux3-action@sha256:f6913db50e76b9ef18770c76db6b44481069101119f05e9b023acd9c42d646b5`  
**Git Tag:** `submit-rc4.2-2026-12-09` (commit `768a87d2`)  
**Code License:** Apache-2.0 (serving, smoothing, camera-order detection, and evaluation tooling only; FLUX 3 Action DROID weights remain under the FLUX Kommunity License v1.0, shipped in `/opt/flux3_action/LICENSE.md` and `NOTICE`).

---

## 1. Problem Statement & Hardware Envelope

The PhAIL Stage-2 evaluation runs each submitted policy container offline (`--network=none`) on a **`1g.24gb` RTX PRO 6000 Blackwell MIG slice** (24 GiB VRAM, 25% of GPU SMs/memory bandwidth), serving up to **12 concurrent rollout sessions** across four simulated sub-evals (`molmo.stage_2`, `molmo.lab_v5`, `robolab.stage_2`, `robolab.lab_v5`) — with the exact same image advancing to unpublished tasks and a real **Franka Research 3 (FR3)** robot.

Our base model is Black Forest Labs' **FLUX 3 Action DROID (`variants/sd-fp8r`)**, a 1-step distilled 6.78B-parameter FP8 Diffusion Transformer (`FP8RInferenceDiT`) paired with a `Qwen3-VL-4B` text encoder and a 32-step (`2.13 s` at 15 Hz) joint-position action chunker. Out of the box, deploying this model reliably under a 24 GB MIG slice with 12 concurrent sessions and real-robot safety constraints exposes five concrete engineering problems:

1. **VRAM ceiling (24 GiB):** Keeping both the 6.8B FP8 DiT and an unpruned `Qwen3-VL-4B` text encoder resident on GPU exceeds or crowds 24 GiB once CUDA graph pools and activation buffers are allocated.
2. **Compilation & latency stability:** Dynamic prompt lengths trigger `torch.compile` recompilations under load, blowing past the 15 s per-call timeout.
3. **Randomized shoulder camera order:** `molmo.stage_2` flips `exterior_sides` 50/50 per episode (`['left', 'right']` vs `['right', 'left']`), while FLUX 3 Action DROID expects canonical `[wrist, left_shoulder, right_shoulder]` order.
4. **Chunk-splice acceleration spikes on real FR3:** Without native RTC (`rtc_max_prefix=0`), splicing consecutive 32-tick chunks under variable cloud queue wait produces **51.6–137 rad/s²** joint acceleration spikes — far above Franka FR3's `libfranka` `kMaxJointAcceleration` (`7.5–20.0 rad/s²`).
5. **Cloud queue contention & evaluation noise:** Up to 12 concurrent sessions contend on a single ~300 ms/call MIG slice (`~3.3 calls/s` capacity), creating `Q p50 ≈ 0.1–1.2 s` (`Q max > 3 s`) and large run-to-run score swings (`±8.5%` on the exact same image).

---

## 2. Architecture & Serving Optimizations

### 2.1 Fitting 6.8B FP8 + Exact BF16 Text Encoder into 19.6 GiB with Zero Recompiles

- **Native CUTLASS `sm_120` FP8 + CUDA Graphs:** Profiling (`TORCH_LOGS="cudagraphs,recompiles"`) confirmed `FP8RInferenceDiT` (`6,778.3M` `float8_e4m3fn` parameters) spends 68.1% of GPU time in native CUTLASS `sm_120` `_scaled_mm` and 24.0% in FlashAttention inside active CUDA graphs. At `B=1`, the sequence length is `3,173` tokens (`text=80, video=2720, video_cond=340, action=32, action_cond=1`), which already saturates FP8 Tensor Cores (batching `B=6` yielded only `0.9%` higher throughput/item at `+6.2 GiB` VRAM, so we kept `B=1` serialized inference).
- **Text-Encoder Pruning:** `Qwen3-VL-4B` is used strictly for language conditioning. Pruning the unused visual tower and untied `lm_head` allows the exact BF16 text encoder to stay resident on GPU (`~17.8 GiB` container / `19,622–19,699 MiB` peak system VRAM across 12 concurrent sessions), delivering **`40.7 ms` prompt cache misses** and **0 recompiles** via `fixed_length=80` padding.
- **Offline Determinism:** Cold offline (`--network=none`) startup completes in **`151 s`** (well under the 30 min limit); image size is **`35.06 GB` unpacked / `19.56 GB` compressed / `62,043` files**.

### 2.2 Bounded Multi-Frame Camera-Order Voter (`ShoulderCameraVoter`)

In `policies/flux3-action/serving/camera_detector.py`, we resolve 50/50 randomized shoulder-camera swaps without relying on any simulator metadata flag (none exist in the serving code):

- **Geometric cue:** Computes low-saturation (`sat < 0.22`) neutral-edge density in the outer left vs. right thirds of each exterior image. In canonical DROID / Franka FR3 geometry, the robot column, black base, and cable chain sit in the right outer third of the left-shoulder view (`+score`) and left outer third of the right-shoulder view (`-score`).
- **Bounded voting & safe fallback:** Accumulates edge-mass-weighted votes over at most `max_votes = 4` initial calls, then **hard-locks** for the rest of the episode (never flipping mid-episode). If `|avg_margin| < 0.15` at lock, it falls back safely to canonical stream-name order (`swapped = False`). Identical 2-camera pairs (`MAD < 2.0`) immediately no-op.
- **Verification:** `120/120` (100%) on MolmoSpaces validation, `10/10` bitwise-exact dual-order replay (`0.0` max diff when exterior streams are swapped), `12/12` antisymmetry on real DROID (`lerobot/droid_100`), and `0` false swaps observed across canonical `molmo.lab_v5` and `robolab.*` cloud logs (with expected `17–21` swaps per 50-episode `molmo.stage_2` run).

### 2.3 Conservative FR3 `SpliceSmoother` & Per-Call Latency Estimation (`rc4.2`)

Positronic's real FR3 driver (`franka.py`) uses `SoftwareImpedance` with velocity slew caps but no Python-level acceleration limiter, leaving FCI reflex stops active. In `policies/flux3-action/serving/splice_smoother.py`:

- **Exact prefix tracking (`merge='observation'`):** Uses the client-executing remaining trajectory prefix (`remaining_actions` starting at `t_obs`) across ticks `0 .. skip_ticks`, then cosine-blends into the newly predicted chunk over `blend_steps = 5` ticks.
- **Per-call delay estimation (`rc4.2` fix):** Early versions (`rc4.1`) used `max(last 5)` latencies to compute `skip_ticks`, meaning a single transient 2 s cloud queue spike poisoned the next 5 fast calls. `rc4.2` computes `delay_est = queue_wait_s + infer_s + 0.03` strictly from the **current** call.
- **Conservative FR3 kinematic envelope:** Enforces per-tick joint velocity (`[1.80, 1.80, 1.80, 1.80, 3.00, 2.80, 3.00] rad/s`) and acceleration (`[10.0, 5.5, 7.5, 9.0, 11.0, 14.0, 14.0] rad/s²`, ~65–73% of FR3 FCI limits) across all 32 ticks, dropping peak arm acceleration from **`51.6 rad/s²` (`rc3a`) to `14.0 rad/s²` (`rc4.2`)** with **`0/7` FR3 violations**. Verified on the physical Franka FR3 across 21 cluttered real-robot episodes (`11/21` = `52.4%` across 10 tasks, including `9/12` = `75.0%` with `0` safety stops across the first six core tasks).
- **Gripper splice guard:** Leaves gripper commands unclamped while filtering `<2`-step spurious open dips across chunk splices.

---

## 3. Reproducible Latency-Trace Testing on `1g.24gb+gfx` MIG

A major lesson of this competition is that **fast local GPUs hide cloud contention**: a full RTX PRO 6000 runs `sd-fp8r` in ~90 ms, whereas the cloud `1g.24gb` MIG slice runs at **`~300 ms`** and experiences multi-second queue bursts under 12 concurrent sessions.

To reproduce cloud conditions faithfully without burning cloud submissions:
1. We provisioned a Spot `g4-standard-48` (RTX PRO 6000 Blackwell 96 GB, 48 vCPUs) and partitioned it into **three isolated `1g.24gb+gfx` MIG slices** with hardware EGL (`MUJOCO_GL=egl`, `wall/sim ≈ 1.1–1.8×`), each pinned to **16 dedicated vCPUs** (`--cpuset-cpus` + `taskset`) so CPU preprocessing could not cross-contaminate slices.
2. **Calibration:** Single-session `infer p50` on our MIG slice measured **`300.0 ms`** (`0.987×` of the cloud's `304 ms`).
3. **12-Session Burst Load:** Alongside each evaluated episode, 11 background sessions replayed realistic burst arrivals (`--cadence-s 6.3 --stagger-cap-s 2.0`), producing `Q p50 ≈ 515–554 ms` — matching cloud contention.
4. **Matched 100-Seed Showdown** (`50` exact `molmo.stage_2` + `50` diverse multi-skill seeds, Wilson 95% CIs + paired exact McNemar):

| Candidate | Strict (100 seeds) | 95% Wilson CI | Native | Infer p50 | Q p50 | Paired vs `rc3a` |
|---|---:|---|---:|---:|---:|---|
| `rc3a` (baseline, `after_previous`) | `19/100` (`0.190`) | `[0.125, 0.278]` | `27/100` | `324.9 ms` | `554.4 ms` | — |
| `rc4.2 (max_sec=1.2)` | `24/100` (`0.240`) | `[0.167, 0.332]` | `37/100` | `275.6 ms` | `527.9 ms` | `+5` |
| **`rc4.2 (max_sec=0.65)` (Winner)** | **`26/100` (`0.260`)** | **`[0.184, 0.354]`** | **`34/100`** | **`275.6 ms`** | **`515.0 ms`** | **`+7` (`11` won / `4` lost, `p=0.1185`)** |

---

## 4. Cloud Results & Honest Failure Analysis

### 4.1 Stage-2 Cloud Runs

| Run ID | Candidate | Date | `molmo.stage_2` | `molmo.lab_v5` | `robolab.stage_2` | `robolab.lab_v5` | Total |
|---|---|---|---:|---:|---:|---:|---:|
| `125606c788fbb2bf` | `rc3a` | Dec 7 | `0.1800` (9/50) | `0.4545` (25/55) | `0.6865` | `0.4000` (22/55) | `43.01%` |
| `3eecb68f5d41f9c9` | `rc4.1` | Dec 8 | `0.1800` (9/50) | `0.3091` (17/55) | `0.5366` | `0.3818` (21/55) | `35.16%` |
| `74ec2a70b8a7b307` | `rc3a` (resub) | Dec 8 | `0.1600` (8/50) | `0.3091` (17/55) | `0.5482` | `0.3636` (20/55) | `34.48%` |
| `5958471fc97e5a31` | `rc4.2 (0.65)` | Dec 9 | `0.1800` (9/50) | `0.3636` (20/55) | `0.6649` | `0.3273` (18/55) | `38.21%` |
| `f46c76d4fad929c` | `rc4.2 (0.65)` | Dec 10 | `0.1600` (8/50) | `0.3273` (18/55) | `0.6433` | `0.3273` (18/55) | `36.27%` |
| **`7185c4b91ae60917`** | **`rc4.2 (0.65)` (Final)** | **Dec 10** | **`0.2000` (10/50)** | **`0.4727` (26/55)** | **`0.6525`** | **`0.4364` (24/55)** | **`44.11%`** |

*Note on variance:* Across our six Stage-2 cloud runs, total scores spanned **`34.5%` to `44.1%`** (`9.6`-point range): identical `rc3a` swung `8.5` points (`43.01%` → `34.48%`) between Dec 7 and Dec 8, and identical locked `rc4.2` (`f6913db5...`) spanned **`7.8` points (`36.27%`, `38.21%`, `44.11%`)** across three runs — demonstrating why single-run cloud comparisons can easily mislead without local paired-seed testing. Our final locked entry is `rc4.2` run **`7185c4b91ae60917`** (**`44.11%` Total**, Rank `#26` / 68 on the Stage-2 leaderboard, `+4.9` points above the `pi0.5` `39.2%` baseline).

### 4.2 Where the MolmoSpaces Gap Actually Lives

Across all four cloud runs (`105` MolmoSpaces episodes = `50` `molmo.stage_2` + `55` `molmo.lab_v5`):
- **Always pass (4/4):** `13/105` (`12.4%`)
- **Flaky (1–3/4):** `33/105` (`31.4%`) — `12` in `molmo.stage_2`, `21` in `molmo.lab_v5`
- **Always fail (0/4):** **`59/105` (`56.2%`)** — dominated by `put-in container` (`8/9` always 0/4), `drawer` (`5/7`), `stack` (`2/2`), `FrankaPickandPlaceDroidMiniBench` (`9/9`), `FrankaOpen*` (`4/4`), and `FrankaPickHardBench` (`8/9`).

Even the union of every episode solved at least once across four runs is `46/105` (`43.8%`), showing that the majority of MolmoSpaces failures are **model-limited** rather than serving-limited.

### 4.3 Real-Robot Franka FR3 Validation

A central lesson of the PhAIL competition is that simulation-only optimization can severely hurt real-robot transfer. In the organizers' 10 November real-robot audit (*"The top 10 teams on a real robot and on RoboLab"*, 14 November 2026, [competition.phail.ai/updates#robot-check-2026-11-10](https://competition.phail.ai/updates#robot-check-2026-11-10)), the top-10 MolmoSpaces teams scored **3% (`7/270`)** on the real Franka FR3 with **11% (`30/270`) safety stops**, compared to **42% (`21/50`)** success and **2% (`1/50`)** safety stops for public models.

By keeping our conservative FR3 kinematic envelope (`14.0 rad/s²` cap, `0/7` FR3 violations) and avoiding simulation-overfitted hacks, our policy achieved **`9/12` (`75.0%`) with `0/12` safety stops** across the first six cluttered core tasks, and **`11/21` (`52.4%`) overall (`9/19` = `47.4%` on locked `rc4.2`, only `1/21` safety stop)** after extending to four harder long-horizon/deformable tasks on the Positronic Robotics Franka FR3 rig (`production` preset, tested with both left- and right-side external camera placements):

| Run ID | Image | Task | Clutter / Side Cam | Result | Safety Stops | Links |
|---|---|---|---|---:|---:|---|
| `6d093a055ec16973` | `rc3b` | `banana-on-left-plate` | Cluttered · left | **`2/2` (100%)** | `0` | Archived |
| `445ba6dda6739b7b` | **`rc4.2` (final)** | `sponge-in-bowl` | 6 objects · left | **`2/2` (100%)** | `0` | Archived |
| `445ba6dda6739b7b` | **`rc4.2` (final)** | `close-the-drawer` | 6 objects · left | **`2/2` (100%)** | `0` | Archived |
| `f9f165b8a5673d9` | **`rc4.2` (final)** | `open-the-drawer` | 8 objects · right | **`2/2` (100%)** | `0` | Archived |
| `f9f165b8a5673d9` | **`rc4.2` (final)** | `marker-in-mug` | 7 objects · right | **`1/2` (50%)** | `0` | Archived |
| `f9f165b8a5673d9` | **`rc4.2` (final)** | `stack-the-cups` | 6 objects · right | **`0/2` (0% full; 1/2 stacked 1 cup)** | `0` | Archived |
| `4248bafbf032332e` | **`rc4.2` (final)** | `flip-over-the-plate` | Cluttered · 90 s cap | **`1/2` (50%)** | `0` | Archived |
| `4248bafbf032332e` | **`rc4.2` (final)** | `three-spoons-into-grey-tote` | Cluttered · 90 s cap | **`1/2` (50%)** | `0` | Archived |
| `4248bafbf032332e` | **`rc4.2` (final)** | `cup-in-drawer-then-close` | Cluttered · 90 s cap | **`0/2` (0%)** | `1` | Archived |
| `4248bafbf032332e` | **`rc4.2` (final)** | `fold-the-towel` | Cluttered · 90 s cap | **`0/2` (0%)** | `0` | Archived |
| `18cec4eb4bb59780` | **`rc4.2` (final)** | `fold-the-towel` | Cluttered · 120 s cap | **`0/1` (0%, reached `"moving it"`)** | `0` | [Replay](https://app.positronic.ro/v/7d/d0OAL6k8LHMeOuvfoUSSXA/) · [Report](https://app.positronic.ro/v/7d/JTVuqmqdP74jdtFgsWSyvA/) |

Notably, both **`close-the-drawer` (`2/2`)** and **`open-the-drawer` (`2/2`)** succeeded 100% on the physical Franka FR3 despite drawer and `FrankaOpen*` tasks failing `5/7` and `4/4` in MolmoSpaces simulation—highlighting the sim-to-real gap and validating our decision not to sacrifice real-robot safety margins for simulator-specific hacks.

---

## 5. What Didn't Work (Negative Results Worth Sharing)

We tested and explicitly rejected seven plausible hypotheses based on controlled paired data:

1. **L4 GPUs (`sm_89`) for `sd-fp8r`:** `torch.compile(max_autotune_gemm)` failed SM-count checks and timed out (`>600 s`) compiling `sd-fp8r`; Blackwell `sm_120` MIG was required for faithful benchmarking.
2. **Multi-step `gd-fp8r` (2-step & 4-step) & Custom Kernels:** On a fair full-card test matching MIG inference latency (`4-step` `infer p50 = 285.9 ms`, `Q p50 = 565.8 ms` vs. `1-step` on `1g.24gb`), at 50 matched seeds **1-step beat both (`13/50` vs `10/50` 2-step vs `10/50` 4-step)**. Custom kernel work was closed immediately.
3. **Gripper "Snap-Closed" Rule for Pick Slips:** Auditing the 8 native-success-but-strict-fail episodes in `rc4.2` showed that in all **5/5 pick slips** (knife, ladle, fork, spatula, blade), the model's raw `target_grip` was **already `0.92–1.00`** during lift. A snap-closed threshold would have been a no-op; dropped.
4. **Adaptive Load-Reduction for Flaky MolmoSpaces Tasks:** Correlating the 33 flaky cloud tasks against run-level queue wait showed **no positive gain from lower queue wait** (`rc4.1_d8` had 4–12× lower `Q p50` than `rc3a_d7` and `rc4.2_d9`, yet scored equal or lower: `5/12` on `molmo.stage_2`, `8/21` on `molmo.lab_v5` vs `16/21` and `11/21`). On our 300 local MIG episodes, within-seed per-episode arm-wait on the 20 flaky seeds was a coin flip (`11/20` higher on fail vs `9/20` higher on pass). Dropped.
5. **Playback `fps` Scaling & Widening FR3 Limits:** Rejected to preserve real-robot Franka FR3 safety margin (`14 rad/s²` cap, verified `6/6` on hardware).
6. **16B `Cosmos3-Nano-Policy-DROID` (Pure-Safetensors FP8 on `1g.24gb` MIG):** Quantizing all 504 decoder Linears of official `nvidia/Cosmos3-Nano-Policy-DROID` to FP8 (`17.64 GB` checkpoint) fit comfortably in VRAM (`17.5 GiB` single-session / `18.0 GiB` 12×), but latency on `1g.24gb` killed viability: default `4-step CFG=3` took `3,334 ms`, `2-step CFG=3` `1,681 ms`, `2-step no-CFG` `895 ms`. Only `1-step no-CFG` (`509 ms` single-session, an 8× cut on a non-1-step-distilled model) met `< 600 ms`, and under 12-session burst load it still suffered `2,857 ms` queue p50 (`5,422 ms` max wall) and `56–61%` estimated arm-wait. Dropped.
7. **Direct 1-Step (`t=0.999`) MSE LoRA Fine-Tuning of Distilled `sd-fp8r`:** We dequantized `sd-fp8r` to BF16, attached LoRA (`r=32, alpha=32`, `18.68M` params across the 60 `action_prediction_droid` Linears), trained for 2,000 steps (`batch_size=16`: 11 MolmoBot-Data + 5 real DROID windows/step, properly resampled `10 Hz → 15 Hz`, `t >= 1`, normalized `[0, 1]` gripper, zero val leakage), and re-quantized rowwise back to `sd-fp8r` (preserving `282 ms` infer p50 on `1g.24gb+gfx`). **Result — open-loop MSE dropped monotonically while closed-loop MIG success collapsed monotonically:**

| Checkpoint | `molmo_val` arm / grip MSE | `droid_val` arm / grip MSE | Closed-Loop MIG (`25` matched seeds) | Paired vs `rc4.2` |
|---|---:|---:|---:|---:|
| `rc4.2` (unmodified `sd-fp8r`) | `0.1934` / `0.4716` | `0.0468` / `0.1361` | **`6/25` (`24.0%`)** | baseline |
| `lora_s500` | `0.1652` (`-14.6%`) / `0.4173` (`-11.5%`) | `0.0444` (`-5.2%`) / `0.1410` | `4/25` (`16.0%`) | `+1 / -3` (`-2`) |
| `lora_s1000` | `0.1441` (`-25.5%`) / `0.3474` (`-26.3%`) | `0.0657` (`+40.4%`) / `0.1760` | `1/25` (`4.0%`) | `+0 / -5` (`-5`) |
| `lora_s2000` | `0.1358` (`-29.8%`) / `0.3341` (`-29.2%`) | `0.0661` (`+41.3%`) / `0.1754` | *(stopped early)* | — |

   *Takeaway:* Direct L2 MSE at `t=0.999` pushes a 1-step distilled shortcut/flow model toward conditional mode-averaging rather than preserving its sharp 1-step transport map—and `allenai/molmobot-data` lacks Franka open/close tasks (`DoorOpeningDataGenConfig` is `rby1m`), eroding drawer/door skills. Fine-tuning a 1-step distilled policy requires adapting the multi-step teacher across random `t ∈ [0, 1]` and re-distilling.

---

## 6. Reproducibility

A fresh clone of this repository rebuilds the exact submitted container image from scratch using `./scripts/build_flux3.sh` (which auto-clones `Positronic-Robotics/positronic` at the pinned commit `05afff75` and pulls FLUX weights from Hugging Face):

```bash
./scripts/build_flux3.sh
```

All Step 7 gates (`--network=none` offline startup, 12-session concurrency & VRAM ceiling, 10-episode dual-order camera-swap bitwise replay, and 12-session burst load) passed on the rebuilt image prior to pushing `submit-rc4.2-2026-12-09`.

---

## 7. Acknowledgements

Robot evaluation data and physical-robot rollouts were provided by **Positronic Robotics**. The robot evaluations in this work ran on the Positronic Robotics platform (https://positronic.ro).
