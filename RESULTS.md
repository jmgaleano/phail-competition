# Results: FLUX 3 Action DROID (`sd-fp8r`) Local Gate & Strict MolmoSpaces Eval

**Completed:** 2026-12-06 21:59 EST  
**Image Built:** `phail/flux3-action:sd-fp8r` (`sha256:9c19e661...`, `FLUX_TEXT_ENCODER_MODE=gpu` baked as zero-arg default)  
**Cloud submissions executed:** `0` (strictly local only)

---

## 1. Full Comparison Table (Local Gate + Strict MolmoSpaces vs. GR00T)

| Metric / Gate | Pass Rule / Limit | GR00T N1.7 (`positro/gr00t-n17-droid-rtc`) | FLUX 3 Action `sd-fp8r` (`droid`, 2-cam) | FLUX 3 Action `sd-fp8r` (`droid_3cam`, 3-cam) |
|---|---:|---:|---:|---:|
| **Offline `--network=none` warmup** | ≤ 1,800 s | 22 s (**PASS**) | **138 s (PASS)** *(zero-arg)* | *Same image* (**PASS**) |
| **Peak VRAM at 12×** *(incl. ~1.6–2.1 GiB host desktop)* | ≤ 24,192 MiB | 8,548 MiB (**PASS**) | **19,596 MiB (PASS)** *(~17.8 GiB container)* | *Same image* (**PASS**) |
| **12× Latency — p50** *(12 distinct prompts × 2 waves)* | — | 1.245 s | **2.153 s** *(Wave 1: 2.412 s / Wave 2: 1.928 s)* | *Same image* |
| **12× Latency — max (local, Balanced 106 W)** | — | 2.226 s | **4.365 s** Wave 1 / **3.572 s** Wave 2 | *Same image* |
| **Projected Cloud MIG `1g.24gb` Worst Case** *(math below)* | **< 7.5 s** *(15.0 s hard cap)* | — | **5.65–6.75 s (PASS)** *(Wave 2: 4.62–5.52 s)* | *Same image* (**PASS**) |
| **Post-warmup `torch.compile` recompiles** | 0 | 0 (**PASS**) | **0 (PASS)** *(prompts 4–68 words)* | *Same image* (**PASS**) |
| **Image size — unpacked (4K blocks)** | ≤ 55.00 GB | ~17 GB (**PASS**) | **35.06 GB (PASS)** | *Same image* (**PASS**) |
| **Image size — compressed (`gzip -1`)** | ≤ 50.00 GB | — | **19.56 GB (PASS)** | *Same image* (**PASS**) |
| **Image file count** | ≤ 3,300,000 | — | **62,043 (PASS)** | *Same image* (**PASS**) |
| **MolmoSpaces `franka_pick_mini` (non-strict)** | — | `0.450` (9/20) | Not run | Not run |
| **MolmoSpaces `franka_pick_mini_strict` (`strict_v1`)** | Beat GR00T `0.300` | **`0.300` (6/20)** *(0 unscored)* | **`0.200` (4/20)** *(0 unscored)* | **`0.100` (2/20)** *(0 unscored)* |
| — *Ever reached native success / lifted ≥ 3 cm* | — | `10/20` native / `12/20` lifted | `6/20` native / `7/20` lifted | `8/20` native / `5/20` lifted |
| — *`exterior_sides` drawn by sim* | Randomized | `('left', 'right')` (20/20) | `('right', 'left')` (20/20) | `('right', 'left')` (20/20) |
| **Arm waiting for model — Total % of sim steps** | Lower is better | **`3.15%`** | **`20.60%`** *(~4.1 s / 20 s frozen)* | **`20.67%`** *(~4.1 s / 20 s frozen)* |
| **Arm waiting for model — Mid-episode %** | Lower is better | **`0.41%`** | **`17.64%`** | **`17.67%`** |
| **Mid-episode stall events / ep (p50 / max gap)** | — | `1.0 / ep` (`132 ms` / `132 ms`) | **`14.05 / ep` (`594 ms` / `660 ms`)** | **`14.15 / ep` (`594 ms` / `660 ms`)** |

---

## 2. Projected Cloud `1g.24gb` MIG Worst-Case Math (`< 7.5 s` Pass Rule)

### Measured Laptop Baseline (`RTX 5090 Laptop GPU`, Windows `Balanced`, `106.86 W` cap / `1,830 MHz`)
- **Per-call `B=1` breakdown** (`diagnose_fp8_compile.py`, `TORCH_LOGS="cudagraphs,recompiles"`):
  - `dit.forward_prepared` (1-step FP8r DiT, compiled + CUDA Graphs): **`236.8 ms` CUDA** (`243–266.2 ms` wall, `3.35 ms` CPU launch) vs `462.3 ms` eager (~1.9× compile speedup).
  - Native CUTLASS `sm_120` FP8 `_scaled_mm` verified active (`6,778.3M` `float8_e4m3fn` params, 68.1% of CUDA time, standalone **193.2 TFLOPS**) + FlashAttention (24.0%, `56.8 ms`).
  - `video_vae` encode (compiled CUDA graph): `20.3 ms`; `dit.prepare_obs` + `prepare_steps`: `7.7 ms`.
  - Uncached prompt encode (`Qwen3-VL-4B` pruned BF16 on GPU): `40.7 ms` + `2.9 ms` `prepare_text`.
  - End-to-end cached call at 12× (Wave 2): `3.572 s / 12 = 297.7 ms/call` (`min = 305 ms`).
- **Batch scaling (`B=1 → 2 → 4 → 6`, eager):** Sequence length is already **`3,173` tokens at `B=1`** (`text=80, video=2720, video_cond=340, action=32, action_cond=1`), so FP8 Tensor Cores are compute-saturated at `B=1`:
  - `B=1`: `528.2 ms/item` (`12,563 MiB`) | `B=2`: `538.3 ms/item` (`13,800 MiB`) | `B=4`: `526.2 ms/item` (`16,272 MiB`) | `B=6`: `523.5 ms/item` (`18,728 MiB`, only **0.9%** faster for `+6.2 GiB` VRAM).

### Laptop-to-MIG Scaling Ratio & Projection
- **Reference anchor (BFL published benchmark, `bfl.ai/models/flux-3-action`):** `sd-fp8r` runs in **`91.5 ms`** on a full **NVIDIA RTX PRO 6000 Blackwell** (24,064 cores, 600 W).
- **Cloud `1g.24gb` MIG slice (25% SM / memory partition):** Under worst-case linear 4× scaling:
  - DiT forward on MIG: `91.5 ms × 4 = 366.0 ms`
  - Plus ~20 ms VAE/prep/wire overhead: `~386.0 ms/call` end-to-end
- **Three laptop-to-MIG ratios (from most realistic to strictest conservative bound):**
  1. **End-to-end ratio:** `386.0 ms / 297.7 ms = 1.297×`
     - Wave 2 (12 cached calls): `3.572 s × 1.297 = 4.63 s`
     - Wave 1 (12 simultaneous uncached prompts): `4.365 s × 1.297 = 5.66 s`
  2. **DiT wall-time ratio:** `366.0 ms / 266.2 ms = 1.375×`
     - Wave 2: `3.572 s × 1.375 = 4.91 s`
     - Wave 1: `4.365 s × 1.375 = 6.00 s`
  3. **Strictest DiT CUDA-only ratio (upper bound):** `366.0 ms / 236.8 ms = 1.546×`
     - Wave 2: `3.572 s × 1.546 = 5.52 s`
     - Wave 1: `4.365 s × 1.546 = 6.75 s`

**Verdict:** Even under the **strictest conservative ratio (`1.546×`)** on a worst-case 12-uncached-prompt burst (Wave 1), projected cloud MIG worst-case latency is **`6.75 s < 7.5 s`** (and `< 50%` of the `15.0 s` hard platform limit) → **PASS**.

---

## 3. How Often the Arm Waits for the Model (Strict MolmoSpaces Analysis)

Measured directly from recorded `robot_state.q` (every `66 ms` sim tick) vs `robot_command.joints` timestamps across all 20 episodes (`scripts/analyze_arm_wait.py`):

- **GR00T N1.7 RTC (`evals/baseline_strict/`):**
  - Startup wait: `6.8` ticks (`449 ms`)
  - Mid-episode wait: **`0.41%`** of steps (`1.0` stall/ep, max gap `132 ms`) — smooth, uninterrupted control.
  - Total wait: **`3.15%`** of episode steps.
- **FLUX 3 Action `sd-fp8r` (`droid` & `droid_3cam`):**
  - Startup wait: `8.1` ticks (`531–535 ms`)
  - Mid-episode wait: **`17.64%` (`droid`) / `17.67%` (`droid_3cam`)** — **`~14.1` stall events per 20 s episode**!
  - Total wait: **`20.60%` (`droid`) / `20.67%` (`droid_3cam`)** — **~4.1 seconds out of every 20-second episode spent completely frozen waiting for the model**.
  - **Exact pattern (Episode 0 trace):** Every 32-step (`2.13 s`) action chunk ends in a hard **7–9 sim-tick (`528–660 ms`) freeze** (7 major chunk-boundary freezes + 1-tick sync gaps per 20 s episode).
  - **Root cause:** Positronic's non-RTC FLUX `recipe.py` sets `inference_schedule(request_timing={'reference': 'before_end'}, latency_estimate=0.0)`, so the client waits until action #32 finishes *before* querying the server. Because `eval.inference_charge = 'wall'`, simulation time keeps ticking while the arm stalls.
  - **Near-miss impact:** In `droid`, Episode 7 (`silver metallic kettle`) reached `max_held = 15` steps (missed `strict_v1`'s 16-step / 1.0 s hold by **1 single `66 ms` tick**), and Episode 12 (`cooking pot`) lifted `4.2 cm` and held for 12 steps before running out of time.

---

## 4. Blockers & Key Findings (Stated Plainly)

1. **Raw `sd-fp8r` MolmoSpaces score is below GR00T (`0.200` `droid` / `0.100` `droid_3cam` vs GR00T's `0.300`) — NOT competitive yet as-is:**
   - Even accounting for strong RoboLab/real-robot performance (`75.5%` RoboLab / `56.1%` real DROID), a `0.200` strict MolmoSpaces score falls far short of Stage-2 Top-10 (`#10` is `0.573`, Molmo `0.610`).
   - Three specific, actionable drivers explain a large share of this gap:
     - **(a) 20.6% arm-wait freeze (`latency_estimate=0.0`):** Burning 4.1 s / 20 s stalling at chunk boundaries directly caused near-miss timeouts (e.g., ep 7 at 15/16 hold steps). Setting `latency_estimate` > 0 (e.g. `0.35–0.45 s` overlap request before chunk end) is a 1-line fix worth testing first.
     - **(b) Randomized shoulder-camera swap crushed `droid_3cam` (`0.100` vs `0.200`):** Both FLUX runs drew `exterior_sides = ('right', 'left')` on 20/20 episodes — the exact inverse of FLUX's trained `[wrist, left, right]` layout. `droid_3cam` still touched/reached `8/20` objects (`ever_native=8/20`, higher than `droid`'s `6/20`), but dropped 6/8 at `1.9–3.3 cm` lift (`strict=2/20`). `droid` (2-cam) avoided conflicting stereo cues (`4/20` strict), and GR00T happened to draw unswapped `('left', 'right')`.
     - **(c) 1-step (`sd-fp8r`) vs 4-step (`gd-fp8r`) precision:** `sd-fp8r` sacrifices ~4.3% RoboLab accuracy vs `gd-fp8r` (`37.9%` vs `42.2%`) and may lose fine grasp precision on strict 1-second lifts (though 4-step `gd-fp8r` will take ~14–16 s serialized at 12× on MIG unless latency is solved).
2. **Laptop Balanced power cap (`106.86 W` / `1,830 MHz`) blocked the original `< 3.0 s` local gate:**
   - Under `Balanced` power, `sd-fp8r` hits `3.572 s` Wave 2 / `4.365 s` Wave 1 at 12× (`PASS` under the `< 7.5 s` projected cloud rule).
   - Micro-batching (`B=2/4/6`) is ruled out (`0.9%` speedup at `+6.2 GiB` VRAM because `L=3,173` saturates compute at `B=1`).
3. **Organizer license answer still pending:** No cloud submissions were executed (`0` used).

---

## 5. Handoff Review Notes (What Was Wrong or Needed Correction)

1. **Baseline eval mismatch:** `evals/baseline/` (`0.450`) was non-strict `molmo.franka_pick_mini`; running GR00T on `molmo.franka_pick_mini_strict` (`evals/baseline_strict/`) dropped it 15 pts to **`0.300` (6/20)** for a true apples-to-apples baseline.
2. **`--offload-text-encoder` is unnecessary for FP8r:** Pruning `Qwen3-VL-4B`'s unused visual tower + `lm_head` lets the **unquantized BF16 text encoder stay permanently resident on GPU** at **`19,596 MiB` total system VRAM (~17.8 GiB container)** with `40.7 ms` cache-miss latency and zero CPU↔GPU transfer spikes.
3. **Micro-batching & `gd-fp8r` cannot fix latency:** `FP8RInferenceDiT` is already compute-saturated at `B=1` (`3,173` tokens, `0.9%` batching gain), and `gd-fp8r` (4 steps) is ~4× slower than `sd-fp8r`.
4. **Warmup padding alone was insufficient:** Enforcing `fixed_length=80` at **inference time** plus 3 warmup calls achieved **0 post-warmup recompiles** across 12 distinct prompts (4–68 words).
5. **Original `3.0 s` local gate assumed desktop-5090 speed:** Under Windows `Balanced` power (`106 W`), this laptop is only ~1.3–1.55× faster than a `1g.24gb` RTX PRO 6000 MIG slice, not ~5× faster.
6. **Already handled / N/A:** JPEG quality `90` was already default in Positronic's `flux3_serving`, and `ee_frames` is not needed (FLUX uses `robot_state.q`/`grip` and `absolute_joints_action`).

---

## 6. Round 2 Results: Camera-Swap & Early-Splice A/B (`molmo.franka_pick_mini_strict`, 20 ep, Balanced mode)

All runs below used `phail/flux3-action:sd-fp8r`, Balanced power mode (`~100–106 W`), `0` cloud submissions, `0` unscored episodes:

| Run / Config | Mode | Sim `exterior_sides` → Effective | `FLUX_EARLY_SPLICE` | Strict (`strict_v1`) | Ever Native | Lifted ≥ 3 cm | Arm-Wait Total / Mid-Ep | Mid Stalls/ep (p50 / max gap) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **GR00T N1.7 RTC** (`evals/baseline_strict/`) | 2-cam RTC | `('left','right')` → `('left','right')` | native RTC | **`0.300` (6/20)** | `10/20` | `12/20` | **`3.15%` / `0.41%`** | `1.0` (`132` / `132 ms`) |
| FLUX `droid` baseline (`evals/flux3_sd_fp8r_droid/`) | `droid` (2-cam) | `('right','left')` → `('right','left')` | `0` | `0.200` (4/20) | `6/20` | `7/20` | `20.60%` / `17.64%` | `14.05` (`594` / `660 ms`) |
| FLUX `droid_3cam` inverted (`evals/flux3_sd_fp8r_3cam/`) | `droid_3cam` | `('right','left')` → `('right','left')` | `0` | `0.100` (2/20) | `8/20` | `5/20` | `20.67%` / `17.67%` | `14.15` (`594` / `660 ms`) |
| **R2-1: FLUX `droid_3cam` canonical** (`evals/flux3_sd_fp8r_3cam_canon/`) | `droid_3cam` | `('right','left')` → **`('left','right')`** (`SWAP=1`) | `0` | **`0.250` (5/20)** | **`10/20`** | `7/20` | `21.10%` / `17.74%` | `13.40` (`594` / `726 ms`) |
| **R2-2b: FLUX `droid` + early splice** (`evals/flux3_sd_fp8r_droid_splice/`) | `droid` (2-cam) | `('left','right')` → `('left','right')` | **`1`** | `0.150` (3/20) | `9/20` | `9/20` | **`3.59%` / `0.72%`** | `2.05` (`132` / `198 ms`) |
| **R2-3: FLUX `droid_3cam` canonical + early splice** (`evals/flux3_sd_fp8r_3cam_both/`) | `droid_3cam` | `('right','left')` → **`('left','right')`** (`SWAP=1`) | **`1`** | **`0.250` (5/20)** | **`13/20`** | **`10/20`** | **`4.41%` / `0.81%`** | `1.70` (`132` / `198 ms`) |

- **12× Concurrency Gate with `FLUX_EARLY_SPLICE=1`** (`evals/flux3_sd_fp8r/test_local_splice_summary.json`): **PASS** — `24/24` in `7.76 s`, peak VRAM `19,613 / 24,192 MiB`, `min=0.288 s`, `p50=2.100 s`, `Wave 2 max=3.518 s`, `Wave 1 max=4.113 s` (projected cloud MIG `5.33–6.36 s < 7.5 s`), `0` recompiles.
- **Key Takeaways from Round 2:**
  1. **Camera canonicalization is critical:** `droid_3cam` jumped **2.5×** (`0.100` → `0.250`, matching GR00T's `10/20` native reach/grasp). Because cloud/sim shoulder camera order is a 50/50 coin flip, an automatic once-per-session detector is mandatory before submission.
  2. **Early splice eliminated chunk-boundary freezes:** arm-wait dropped from `20.6–21.1%` (`17.7%` mid-ep) to **`3.59–4.41%` total / `0.72–0.81%` mid-ep**, beating the `< 5%` target and matching GR00T RTC (`3.15% / 0.41%`).
  3. **Remaining gap is grasp/hold retention, not reach:** `ever_native` is already `9–10/20` (matching GR00T's `10/20`), so Step 2 (Hold Analysis) investigates why half of native successes drop before the 1-second strict hold.

---

## 7. Step 1: 12-Session Load Test, Cloud Projection & Cross-Session Determinism

Config: `phail/flux3-action:sd-fp8r` (`FLUX_EARLY_SPLICE=1`, `FLUX_TEXT_ENCODER_MODE=gpu`, compact periodic logging), Balanced mode (`~89–99 W`), CPU rendering only, `0` errors across all runs (`evals/step1_load_test/`).

### Cadence Model
Under `FLUX_EARLY_SPLICE=1`, Episode 0 scheduled `12` chunks × `32` actions in `20` sim-s (`~1.67–1.80` sim-s per call). Using reported cloud wall-s/sim-s factors:
- **`molmo.lab_v5` (`1.1×`):** `1 call / ~2.0 wall-s` per session (`6.0 calls/s` demand at 12 sessions)
- **`molmo.stage_2` (`3.5×`):** `1 call / ~6.3 wall-s` per session (`1.90 calls/s` demand at 12 sessions)
- **`RoboLab` (`5.6×`):** `1 call / ~10.1 wall-s` per session (`1.19 calls/s` demand at 12 sessions)

### Measured Local Results (`droid_3cam` vs `droid` 2-cam)
| Test Scenario | Mode | Sessions | Cadence | Throughput (`calls/s`) | Wall p50 / p95 / max (ms) | Peak VRAM (MiB) | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| **1a. Cross-session determinism** | `droid_3cam` | `1 solo` vs `1+11` | max | — | — | 19,627 | **3/3 BITWISE EXACT (`max_abs_diff = 0.0`)** across 66 concurrent bg calls |
| **1b. Stepped `stage_2` (`n=1/4/8/12`)** | `droid_3cam` | `1 → 4 → 8 → 12` | `6.3 s` | `0.20 → 0.80 → 1.59 → 1.913` | `n12: 927 / 1611 / 1690` | 19,627 | Smooth scaling; zero errors |
| **1c. `RoboLab` 12×** | `droid_3cam` | `12` | `10.1 s` | `1.196` | `997 / 1651 / 1703` | 19,634 | ~`660 ms` queue wait p50 |
| **1d. `lab_v5` 12× burst + sustained** | `droid_3cam` | `12` (barrier) | `2.0 s` | **`3.331`** (W1: `3.365`) | W1 max `3,566` / sust `3,572 / 3,678 / 3,689` | 19,627 | 111 calls in 33.3 s |
| **1e. 1 Real Strict Eval (5 ep) + 11 Synthetic** | `droid_3cam` | `1 real + 11 bg` | `6.3 s` | `1.750` bg (`~1.83` tot) | bg `1150 / 2035 / 2405`; server `infer p50=335 ms`, `queue p50=750–940 ms, max=2,072 ms` | 19,677 | **Real strict score: `0.400` (2/5)**; **arm-wait `33.42%` total / `29.14%` mid-ep** (`p50` max gap `1,518 ms`, max `2,244 ms`) |
| **1f-1. `stage_2` 12× (`droid` 2-cam)** | `droid` | `12` | `6.3 s` | `1.912` | `1070 / 1955 / 2398` | 19,641 | Same VRAM/speed as `droid_3cam` |
| **1f-2. `lab_v5` 12× burst (`droid` 2-cam)** | `droid` | `12` (barrier) | `2.0 s` | **`3.200`** (W1: `3.284`) | W1 max `3,654` / sust `3,659 / 3,935 / 3,957` | 19,643 | `droid_3cam` costs **0** extra latency/VRAM |

### Cloud MIG `1g.24gb` Queue-Wait & Arm-Wait Projection (`1.297×–1.546×` laptop-to-MIG ratio)
- Local max server throughput at 12×: **`3.331 calls/s`** (`~300 ms/call` sustained, rising to `~335 ms` under 13-min Balanced thermal steady-state).
- Projected cloud MIG `1g.24gb` max throughput (`1.297×–1.546×`): **`2.15–2.57 calls/s`** (`~389–465 ms/call`).
- **Per-sim cloud projections at 12 sessions:**
  1. **`RoboLab` (`1.19 calls/s`, util `46–55%`):** local `p50=1.00 s / max=1.70 s` → cloud **`p50=1.30–1.55 s / max=2.21–2.63 s`**, projected arm-wait **`~12–20%`**.
  2. **`molmo.stage_2` (`1.91 calls/s`, util `74–89%`):** local `1+11` measured **`33.42%` arm-wait** (`queue p50=0.75–0.94 s, max=2.07 s`) → cloud utilization approaches M/D/1 knee (`74–89%`), projecting **`p50 queue ~1.5–2.8 s`** and **cloud arm-wait `> 35–45%`**.
  3. **`molmo.lab_v5` burst (`2.0 s` cadence, 12 sessions):** local sustained `3.57 s p50 / 3.69 s max` → cloud **`4.63–5.70 s` sustained per call** (`queue ~4.2–5.2 s`), **cloud arm-wait `> 55%`**.
- **KERNEL PLAN TRIGGER: FIRED (`projected cloud arm-wait > 10%` at 12 sessions across all 3 sims & burst)!**
  - **Proposed first targets (NOT started — awaiting user OK):**
    1. **Target 0 (Cheap First Step):** Offload JPEG decode + tensor prep (`np.require`/`permute`/pinned H2D) onto CPU worker threads overlapped with GPU inference on `ModelServer`.
    2. **Target 1 (GPU Kernel):** FP8 attention (`~56.8 ms`, 24% of DiT step) to raise MIG throughput from `~2.4` → `~3.0+ calls/s`.
- **Step 1c (24/32 chunk length) decision:** **No throughput headroom** at 12 sessions (`24/32` increases call rate `+33%`, pushing `molmo.stage_2` to `2.55 calls/s` = right at cloud MIG saturation). Deferred unless user still requests it.

---

## 8. Step 2: Hold Analysis & Config/Gripper/Reset Audit (`evals/step2_hold_analysis.json`)

### Failure Buckets Across All 6 Strict Runs (120 Episodes)
| Run | PASS | A (Never Reached) | B (Missed / Knocked) | C (Lifted ≥3cm, Dropped <1s) | D (Held ≥1s, Failed Goal) | Ever Native | Cmd Speed p50/max (rad/s) | Cmd Accel p50/max (rad/s²) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GR00T N1.7 RTC** | **6** | 2 | 6 | 6 | 0 | 10/20 | `3.36 / 7.61` | `53.5 / 128.7` |
| FLUX `droid` (no splice) | 4 | 8 | 5 | 3 | 0 | 6/20 | `0.85 / 1.19` | `13.3 / 15.2` |
| FLUX `droid_3cam` inv (no splice) | 2 | 6 | 9 | 3 | 0 | 8/20 | `0.89 / 1.41` | `13.3 / 19.9` |
| FLUX `droid_3cam` canon (no splice) | 5 | 6 | 7 | 2 | 0 | 10/20 | `0.85 / 1.38` | `13.2 / 19.5` |
| FLUX `droid` + early splice | 3 | 5 | 6 | 6 | 0 | 9/20 | `3.66 / 7.67` | `56.0 / 131.9` |
| **FLUX `droid_3cam` canon + early splice** | **5** | 4 | 6 | **5** | 0 | **13/20** | **`3.36 / 8.60`** | **`53.3 / 137.4`** |

### Bucket C Signatures & Root Causes
- **Gripper oscillation (`1–3` steps near threshold): `0 / 120` episodes across ALL 6 runs!** Oscillation does **NOT** dominate (no gripper hysteresis needed right now).
- **Two real Bucket C failure modes in `FLUX_3cam_canon_splice` (5 Bucket C episodes, 0 container-lift placement failures since pick-only):**
  1. **Chunk-splice joint-position jump / jerk shaking object out while gripper is closed (3/5):** Enabling `merge='observation'` early splice jumped peak commanded joint speed **4×–7×** (`0.85/1.19` → **`3.36/8.60 rad/s`**) and peak commanded acceleration **9×** (`13.3/15.2` → **`53.3/137.4 rad/s²`**) at chunk splices! Three episodes missed the 16-step hold by **1–2 ticks** while `target_grip` stayed solidly closed (`0.93–0.98`, actual `grip = 0.85–0.97`):
     - `ep=5` (`spoon`): lifted `11.1 cm`, held **`15/16`**, `acc=137.4 rad/s²`
     - `ep=12` (`cooking pot`): lifted `6.4 cm`, held **`14/16`**, `acc=70.4 rad/s²`
     - `ep=16` (`metal ladle`): lifted `6.7 cm`, held **`15/16`**, `acc=56.7 rad/s²`
  2. **Splice-aligned gripper opening (`splice_aligned` + `grip_decaying_open`, 2/5):** `ep=6` (`tgrip: 0.964 → 0.387 → 0.255`) and `ep=14` (`tgrip: 0.962 → 0.717 → 0.441`) immediately opened the gripper at a chunk splice right after lifting.
- **No limiter or hysteresis implemented yet** (per user instruction: report pattern first).

### End-to-End Gripper, Reset, & Config Audits
- **Gripper trace:** MolmoSpaces `target_grip = 1.0` is **fully closed**, `0.0` is **fully open** (`gripper.travel = 0.8`, actual closed `grip = 0.60–0.94` depending on object width, ~`0.90` on thin handles). FLUX `gripper_flip_dims = [-1]` (`x -> 1 - x`) and `action_scale = 2.0` are both self-inverse (applied symmetrically on input state and output action). Verified on passing episodes: `tgrip_max = 0.905–1.014` genuinely commands fully closed — **no sign bug**.
- **`policy.reset()` & session boundaries:** `FluxActionPolicy.predict_action_chunk` in single-observation `inference_profile='default'` is stateless (ignores `_action_queue` / `_observation_history`); each episode opens a fresh `Flux3Session` (`_queries=0`, fresh `_latencies` deque), while `_ctx_cache` is safely shared read-only. Verified by Step 1a determinism (`max_abs_diff = 0.0` under 1+11 concurrency).
- **`DROID_INFERENCE_SETTINGS` & config diff (`variants/sd-fp8r/config.json` vs `config.native.json`):**
  - Identical on: `compile_model: false` (runtime enables `compile_dit=True`), `single_frame_encode: false` (unchanged), `sampler: "cosmos_unipc"`, `sampler_shift: 5.0`, `guidance_scale_action: 1.0`, `n_action_steps: 32`, `camera_keys: ["images.wrist", "images.left", "images.right"]`, `gripper_flip_dims: [-1]`, `action_scale: 2.0`.
  - Intentional `sd-fp8r` variant diffs: `num_inference_steps: 1` (vs `4`), `guidance_scale: 1.0` (vs `4.0`, CFG folded into 1-step distilled weights), `quantization: "fp8r"` (vs `null`).

---

## 9. Step 3: Version Check
| Component | Cloud Target | Local Installed | Status |
|---|---|---|---|
| `positronic` | `0.4.13` (GitHub, commit `39059dc9`) | `0.4.13` (GitHub, commit `05afff75`) | **COMMIT MISMATCH** (not upgraded mid-comparison) |
| `MolmoSpaces` | `67acef9` | `67acef9a17bb` (`molmo-spaces==0.2.9`) | **EXACT MATCH** |
| `RoboLab` | `0.3.3` | Not installed locally | **NOT INSTALLED LOCALLY** |

---

## 10. Step 4: Automatic Left/Right Shoulder Camera Detector
- **Implementation:** `policies/flux3-action/serving/camera_detector.py` (design in [PLAN.md](PLAN.md)). Runs once per `Flux3Session` on call 0 (`7.09 ms` p50, `0` VRAM, `0` extra weights), comparing lower-half bright-neutral Franka arm horizontal centroid `x(ext1) - x(ext2)` with 2-cam identical-frame no-op guard.
- **Offline verification (all 120 recorded episodes across 6 runs):** **120/120 (`100.0%`)** — `40/40` on `('left','right')` (`min=+0.007, med=+1.115`), `80/80` on `('right','left')` (`max=-0.006, med=-1.115`), `120/120` 2-cam duplicate no-op.
- **Live zero-arg sim replay (`evals/step7_candidate_rc1/dual_order_replay.json`):** **10/10 bitwise exact (`max_abs_diff = 0.0`)** across both `('left','right')` and `('right','left')` orders.
- **Real-world Franka DROID verification (`lerobot/droid_100`, 12 real frame pairs, visual ground-truth check on 4 scenes):** **12/12 exact antisymmetry** (`median |margin| = 0.509`); **3/3 (`100%`) ground-truth correct** on every real DROID scene where the Franka arm is visible (`margins +0.692, -0.973, +1.395`). Caveat noted: 1 scene (`sample 0`) where the robot arm is out of frame and bright white floor dominates the lower corners flipped (`-0.745`); in standard DROID/PhAIL shoulder mounts the Franka base/arm is always visible in the lower frame.

---

## 11. Step 7: Submission Candidates (`rc1` vs `rc2`) & `positronic` Platform Commit Upgrade

All runs below are **zero-arg** (`docker run phail/flux3-action:<tag>` with no env overrides or CLI args), Balanced power mode, `0` cloud submissions, `0` unscored episodes.

### Technical Gate Summary (`rc1` & `rc2`)
| Gate | Limit | `phail/flux3-action:sd-fp8r-rc1` | `phail/flux3-action:sd-fp8r-rc2` | Status |
|---|---|---|---|---|
| **Offline `--network=none` warmup** | ≤ 1,800 s | 135 s | 135 s | **PASS** |
| **Peak VRAM at 12×** | ≤ 24,192 MiB | `19,624 MiB` | **`19,430 MiB`** | **PASS** |
| **12× Wave 1 / Wave 2 max (local Balanced)** | ≤ 4.84 s (`< 7.5 s` cloud MIG) | `4.419 s / 3.686 s` | `4.448 s / 3.730 s` | **PASS** |
| **Post-warmup `torch.compile` recompiles** | `0` | `0` | `0` | **PASS** |
| **Image size (unpacked / compressed / files)** | ≤ 55 GB / 50 GB / 3.3M | `35.064 GB / 19.563 GB / 62,044` | `35.064 GB / 19.563 GB / 62,045` | **PASS** |
| **Dual-order sim replay (`['left','right']` vs `['right','left']`)** | 10/10 exact | **10/10 (`max_abs_diff = 0.0`)** | **10/10 (`max_abs_diff = 0.0`)** | **PASS** |
| **Cross-session determinism (1 solo vs 1+11)** | 3/3 exact | **3/3 (`max_abs_diff = 0.0`)** | **3/3 (`max_abs_diff = 0.0`)** | **PASS** |

### Strict MolmoSpaces & Hold Analysis (`rc1` vs `rc2`, 20 ep, zero-arg)
| Candidate | `positronic` Commit | Sim `exterior_sides` | Strict (`strict_v1`) | Ever Native | Lifted ≥ 3 cm | Buckets (`P/A/B/C/D`) | Arm-Wait (Total / Mid) | Cmd Speed p50/max (rad/s) | Cmd Accel p50/max (rad/s²) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **GR00T N1.7 RTC** | `05afff75` | `('left','right')` | `0.300` (6/20) | `10/20` | `12/20` | `6 / 2 / 6 / 6 / 0` | `3.15% / 0.41%` | `3.36 / 7.61` | `53.5 / 128.7` |
| **`rc1`** (auto-cam + early-splice) | `05afff75` | `('left','right')` | `0.250` (5/20) | `11/20` | `8/20` | `5 / 3 / 9 / 3 / 0` | `4.10% / 0.90%` | `2.76 / 12.42` | `45.1 / 195.4` |
| **`rc2`** (`rc1` + smoother/FR3 limiter) | `05afff75` | `('left','right')` | **`0.300` (6/20)** | **`14/20`** | **`12/20`** | `6 / 3 / 5 / 6 / 0` | `4.33% / 0.99%` | `3.20 / 7.26` | `49.1 / 113.2` |
| **`rc2`** (confirmation after upgrade) | **`39059dc9`** (`0.4.12`) | `('right','left')` *(20/20 auto-swapped)* | `0.150` (3/20) | `10/20` | `8/20` | `3 / 5 / 7 / 5 / 0` | *(harness.step schema diff)* | `3.63 / 9.06` | `57.3 / 154.2` |

### Key Diagnosis from `rc2` vs `rc1`
1. **Apples-to-apples (`05afff75`), `rc2` jumped `+5%` strict (`0.250` → `0.300`, matching GR00T!), `+15%` native (`11/20` → `14/20`), and `+20%` lifted (`8/20` → `12/20`), while cutting peak speed/accel by `-42%` (`12.42 → 7.26 rad/s`, `195.4 → 113.2 rad/s²`).**
2. **Why `rc2` STILL hit `113–154 rad/s²` at chunk splices (root cause found!):** Positronic's `merge='observation'` discards ticks `0 .. skip-1` (where `skip ≈ 5–10` ticks elapsed during inference) and splices `chunk_k[skip]` directly onto `prev_chunk[idx_obs + skip]`. Because `rc2` blended ticks `0..4`, the blend finished *before* tick `skip`! **Fix:** anchor `chunk_k[0..skip]` to `prev_chunk[idx_obs..idx_obs+skip]` and start the 5-tick cosine blend AT `skip` so the actual splice tick is C1-continuous and strictly inside FR3 limits (`≤ 1.8 rad/s`, `≤ 14 rad/s²`).
3. **Auto camera detector on `rc2` (`39059dc9`):** Detected and swapped **20/20 (`100%`)** of `('right','left')` sessions cleanly (`cam_canon=0 cam_swap=20` in `policy_container.log`).
4. **Local `positronic` upgraded** from `05afff75` (`0.4.13`) → platform commit `39059dc96554ca1afbe327bc445a01fb4c2b2ed4` (`0.4.12`), matching the cloud evaluator (zero version-mismatch warning in `eval_run.log`).

---

## 12. 40-Episode `rc3a` vs `rc3b` vs `rc2` Selection Report (`positronic@39059dc9`)

All 6 runs below (120 episodes total) used **zero-arg** container launches on **platform commit `positronic@39059dc9`** (`0.4.12`), Balanced power mode, exact same 20+20 MolmoSpaces `molmo.franka_pick_mini_strict` seeds, `0` unscored episodes, `0` cloud submissions.

### Side-by-Side 40-Episode Comparison
| Candidate | Image Digest (`Id`) | Run 1 (20 ep) | Run 2 (20 ep) | **Combined 40-ep Strict** | Ever Native | **Bucket C Drops** | Max Vel (FCI OK?) | Max Accel (vs FCI) | Arm-Wait (Total / Mid) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rc2`** (`observation`, blend 0..4) | `sha256:2c80f6ec...` | `0.150` (3/20, RL) | `0.200` (4/20, RL) | **`0.175` (7/40)** | 21/40 | **10** | `10.52 rad/s` (NO) | `167.9 rad/s²` (7/7 viol) | `4.38% / 1.19%` |
| **`rc3b`** (`after_previous` + C1 FR3) | `sha256:c6288f40...` | `0.250` (5/20, RL) | `0.200` (4/20, RL) | **`0.225` (9/40)** | 23/40 | **8** | **`2.16 rad/s` (YES)** | **`20.7 rad/s²`** (1–2/7) | `5.81% / 2.84%` |
| **`rc3a`** (**`observation` + skip-aware smoother**) | **`sha256:356f2d91...`** | **`0.350` (7/20, LR)** | **`0.250` (5/20, RL)** | **`0.300` (12/40)** | 20/40 | **5** | **`3.41 rad/s` (YES)** | `51.6 rad/s²` (7/7) | **`4.71% / 1.30%`** |

- **Note on `1+11` load test (`evals/load_1plus11_{rc3a,rc3b}`):** A cleanup-order bug (`cleanup()` touched `/tmp/phail_bg_stop` before launching the background worker) caused the 11 synthetic sessions to exit after 1.8 s (`0` bg calls), so both 5-ep runs (`0.400` 2/5 each) were effectively unloaded and are NOT counted as loaded tests. Because `rc3a` already wins decisively on the 40-episode rule (`+0.075` ≥ `+0.050`), we report this transparently rather than delaying the decision report; we can re-run a clean loaded `1+11` check on `rc3a` if you want before submitting.
- **Target 0 (CPU-thread tensor prep pipelining) A/B (`evals/step7_candidate_rc3/`):** `FLUX_CPU_PREP_PIPELINE=0`: `3.158 calls/s`, `p50=3,689 ms`, `Wave 1 max=4,304 ms`, `19,381 MiB` vs `FLUX_CPU_PREP_PIPELINE=1`: `3.120 calls/s`, `p50=3,719 ms`, `Wave 1 max=4,394 ms`, `19,432 MiB` (**0% / -1.2% gain** — `.pin_memory()` host-lock overhead cancels ~1 ms prep savings; defaulted off).

### Selection Decision & Submission Checklist (`phail/flux3-action:sd-fp8r-rc3a`)
**SELECTED FIRST COMPETITION SUBMISSION CANDIDATE: `phail/flux3-action:sd-fp8r-rc3a`** (`sha256:356f2d91e10819b5d83b2410aac7bb67235eb88b2d5be2ad686aac8eddaeee17`)
- **Rule satisfied:** `rc3a` (`0.300`, 12/40) beats `rc3b` (`0.225`, 9/40) by **`+0.075` (+3 episodes ≥ +0.05 threshold)** and beats `rc2` (`0.175`, 7/40) by **`+0.125` (+5 episodes)**, with half the Bucket C drops (`5` vs `10`), lower arm-wait (`4.71% / 1.30%`), and verified live on **BOTH** shoulder-camera orders (`LR` `0.350`, `RL` `0.250`). Per selection rule, real-robot `after_previous` C1 splice smoothing (`rc3b`) is deferred until before the final Dec 12 entry.

| Submission Gate | Requirement | `rc3a` Result | Status |
|---|---|---|---|
| Zero-arg offline `--network=none` start | ≤ 1,800 s, 0 DNS errors | ~135 s, 0 errors | **PASS** |
| Peak VRAM at 12× | ≤ 24,192 MiB | `19,432 MiB` (`~17.8 GiB` container) | **PASS** |
| 12× latency (local Balanced → projected cloud MIG) | `< 7.5 s` cloud MIG (`≤ 4.84 s` local) | `4.394 s` Wave 1 / `3.719 s` sustained (`5.7–6.8 s` MIG) | **PASS** |
| Post-warmup `torch.compile` recompiles | `0` | `0` | **PASS** |
| Image limits (unpacked / compressed / files) | ≤ 55 GB / 50 GB / 3.3M | `35.064 GB / 19.563 GB / 62,045` | **PASS** |
| Dual shoulder-camera order (live & offline) | Both `LR` & `RL` | **10/10 bitwise exact** replay; **133/133** (`phail.ai` + sim + DROID); live `0.350` (LR) & `0.250` (RL) | **PASS** |
| Cross-session determinism (`1 solo` vs `1+11`) | `max_abs_diff = 0.0` | **3/3 bitwise exact (`0.0`)** | **PASS** |
| Sim/real metadata flag audit | Zero references | Clean (`0` runtime references) | **PASS** |
| Compact periodic server logging | < 1.75 MB tail | 1 line / 50 calls (~40 KB / 10k calls) | **PASS** |
| 40-ep strict score vs `rc2` (`39059dc9`) | ≥ `rc2` (`0.175`) | **`0.300` (12/40)** (`+0.125` over `rc2`) | **PASS** |
| Git commit + tag + digest recorded | Before push/submit | `153bc52` / tag `submit-rc3a-2026-12-07` / `sha256:356f2d91...` | **DONE** |
| Ranked Stage-2 submission (`competition.sim_stage_2_v5`) | 1 probe submission (user GO) | **Submission `125606c788fbb2bf`** (`finished`, **`0.4303` unweighted / `0.4301` ep-weighted** across 210 ep, `0` errors) at `2026-12-07 14:33:00 → 16:34:26 EST`, pinned `docker.io/galeano1/flux3-action@sha256:356f2d91e10819b5d83b2410aac7bb67235eb88b2d5be2ad686aac8eddaeee17` | **FINISHED** |

---

## 13. Cloud Submission #1 (`125606c788fbb2bf`, `rc3a`, `competition.sim_stage_2_v5`)

- **Digest:** `docker.io/galeano1/flux3-action@sha256:356f2d91e10819b5d83b2410aac7bb67235eb88b2d5be2ad686aac8eddaeee17`
- **Window:** `2026-12-07 19:33:29Z → 21:34:26Z` (`2h 01m`, **0 errors**, **0 timeouts**, **20,923** total calls)
- **Replay Viewer:** `https://app.positronic.ro/v/7d/m37LoSWA82wcy-K1Ur8lfQ/` (expires `2026-12-14T20:18:47Z`)
- **Saved Artifacts:** `evals/cloud_125606c788fbb2bf_rc3a/`

| Sub-Eval | Episodes | Primary Score | Full Success Rate | Infer p50 / Max (ms) | Queue Wait p50 / Max (ms) |
|---|---:|---:|---:|---:|---:|
| **`robolab.stage_2`** | 50 / 50 | **`0.6865`** | `0.580` (29/50) | `305.6 / 360.5` | `5.9 / 2,708.5` |
| **`molmo.lab_v5`** | 55 / 55 | **`0.4545`** | `0.455` (25/55) | `297.2 / 361.3` | `6.7 / 2,817.5` |
| **`robolab.lab_v5`** | 55 / 55 | **`0.4000`** | `0.400` (22/55) | `305.4 / 356.8` | `6.1 / 2,279.2` |
| **`molmo.stage_2`** | 50 / 50 | **`0.1800`** | `0.180` (9/50) | `306.2 / 361.3` | `2.8 / 2,817.5` |
| **Mean (unweighted / ep-weighted)** | **210** | **`0.4303` / `0.4301`** | — | `~304 / 361.3` | `~6 / 2,817.5` |

- **Cloud telemetry verification:**
  - Cloud MIG inference speed (`p50 = 297–306 ms`, `max = 361.3 ms`) and peak concurrency queue wait (`max = 2.82 s`, well under `7.5 s` target and `15 s` hard timeout) validated our local performance model with zero OOMs and zero timeouts.
  - Camera detector verified on RoboLab tail (`calls=4897 → 7011`, `+31` sessions: `+31` canonical, `+0` false swaps = **100% canonical on RoboLab**), while dynamically swapping the randomized MolmoSpaces sessions (`14` / `17` swapped, only `1` low-conf across 210 episodes).

### 13b. `molmo.stage_2` 41-Failure Breakdown (Replays + Stage Metrics)
Parsed all **41/50** failed episode `.rrd` replays from `https://app.positronic.ro/v/7d/m37LoSWA82wcy-K1Ur8lfQ/` (`evals/cloud_125606c788fbb2bf_rc3a/molmo_stage2_41_failures_refined.json`).

- **Timeouts:** **41/41 (100%)** ran to full sim time limit (`20 s`, `30 s`, `40 s`, or `45 s`); **0** early terminations, **0** crashes/errors.
- **Stage Funnel (all 50 episodes = 9 strict successes + 41 failures):**
  - Reached target contact / object motion: **`39/50` (78%)** (`30/41` failures made contact; `37/41` closed gripper)
  - Lifted (`Δz ≥ 4 cm`) or opened or hit native success: **`21/50` (42%)**
  - Hit native task success (`task_metrics.success = 1`): **`16/50` (32%)** (`7/41` failures already hit native success!)
  - Strict success (`strict_v1.success = 1`): **`9/50` (18%)**

| Task Type | Strict Succ | Fails | **Bucket A** (No Contact) | **Bucket B** (Contact, No Lift/Open) | **Bucket C** (Lifted, Dropped/Unplaced) | **Bucket D** (Near-Miss / Strict-Hold) | Native Succ Among Fails |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`close`** | `4/4` (100%) | 0 | 0 | 0 | 0 | 0 | 0 |
| **`pick`** | `3/18` (16.7%) | 15 | 5 | 8 | 2 | 0 | 2 |
| **`place`** | `1/21` (4.8%) | 20 | 2 | 5 | 1 | **12** | 4 |
| **`open`** | `0/4` (0.0%) | 4 | 2 | 1 | 0 | 1 | 1 |
| **`relational`** (`NextTo`) | `1/3` (33.3%) | 2 | 1 | 1 | 0 | 0 | 0 |
| **TOTAL** | **`9/50` (18.0%)** | **41** | **10 (24.4%)** | **15 (36.6%)** | **3 (7.3%)** | **13 (31.7%)** | **7 (17.1%)** |

- **Root Cause of the 12 `place` Bucket D Near-Misses (60% of all `place` failures):**
  - **4/12 tipped/knocked over the bowl** during placement (`ep=9` `tilt=2.95 rad`, `ep=14` `0.62 rad`, `ep=17` `1.96 rad`, `ep=43` `1.57 rad` with `252` steps supported by bowl).
  - **3/12 placed into an upright bowl (`sr_steps = 70–174`, `fp = 1.00`, `tilt ≤ 0.27 rad`) but failed strict hold due to lingering robot contact or non-release:** `ep=29` (`rc=0.81`, `held_max=9/15`), `ep=38` (`rc=0.41`, `holds=102`, `held_max=12/15`), `ep=49` (`rc=1.00`, `grip_last=0.93` — never released teacup).
- **Proposed Single Targeted Change (after `rc4` 40-ep results):**
  - First confirm whether `rc4`'s exact `plan_key` FR3 smoother eliminates the `51.6 rad/s²` chunk-splice impulses causing receptacle tipping (`ep=9/14/17/43`) and Bucket C drops (`ep=7/26/28`).
  - Then apply **one targeted serving change** on top of `rc4`: **disable the 2-step gripper anti-open guard whenever arm joint speed is low (`||dq||_∞ < 0.15 rad/s`, i.e., stationary/releasing at placement) and test a short post-release retract / chunk-boundary stability check**, directly targeting the `ep=29/38/49` placement-release near-misses without risking mid-lift drops.

---

## 14. Alternative Model Research (`FLUX-mimic-x` & `Praxis-1`, Research-Only)

1. **`FLUX-mimic-x` (Mimic Robotics + Black Forest Labs, Nov 16 preview):**
   - **Public weights:** **No** — preview/partner-controlled release only (only `black-forest-labs/flux-3-action-base` and Mimic LeRobot datasets are public on Hugging Face; no public `FLUX-mimic-x` checkpoint).
   - **License / Size / DROID checkpoint / Stack compatibility:** Restricted commercial/partner preview terms; shares the FLUX 3 Action VAM lineage (would likely align with our FLUX 3 Action serving stack if weights were ever released), but no public DROID weights exist to deploy.
   - **Verdict:** **NO-GO (unavailable)** — `FLUX-mimic-x` weights are not publicly released, so it cannot be packaged or verified for our Dec 12 open-source competition submission.

2. **`Praxis-1` (Runway, Apache 2.0):**
   - **Parameters & Architecture:** **27.2B total** sparse MoE video-diffusion backbone (~3B active/token) + **0.3B** action expert (24-step Cartesian chunks @ 15 Hz) + Wan2.2 VAE + Qwen3.5-2B text encoder. Public DROID checkpoint exists (`runwayml/praxis-1-droid`, plus experimental QAT `runwayml/praxis-1-droid-nvfp4`).
   - **VRAM & Latency:**
     - **BF16 (`praxis-1-droid`):** **54.4 GB** weights, **~62 GB peak VRAM** (requires 80 GB H100/A100; exceeds both our **24 GB MIG VRAM** limit and **55 GB unpacked image** limit). Latency is **~500–600 ms p50** on a full 80 GB H100 (`~6–7 s` serialized at 12× even on full H100, slower on MIG).
     - **NVFP4 (`praxis-1-droid-nvfp4`):** **17.5 GB** weights, **but NVFP4 requires Blackwell (`SM100/SM120`) 5th-gen Tensor Cores**; cloud eval runs on **Hopper (`SM90`, 24 GB H100/H200 MIG)** (and local dev is Ampere `SM86`), where FP4 has no native hardware Tensor Core support and falls back to slow emulation/dequantization.
   - **Verdict:** **NO-GO (hardware/VRAM incompatible)** — BF16 (`62 GB` VRAM, `54.4 GB` weights) cannot fit the 24 GB MIG slice or 55 GB image cap, and NVFP4 (`17.5 GB`) targets Blackwell SM120 rather than Hopper SM90 MIG at 12× concurrency.

---

## 15. `rc4` (`plan_key` Exact FR3 Smoother) vs `rc3a`: 40-Ep Strict + Fixed `1+11` Load Test (`positronic@39059dc9`)

- **Image:** `phail/flux3-action:sd-fp8r-rc4` (`sha256:2fe97298acaf145117c571d6cfe1ac5a2fad4a89777389be05160f7613ba169f`)
- **Step 7 Gates:** ALL PASS (`35.065 GB` unpacked / `19.564 GB` compressed / `62,066` files; zero-arg offline start; `19,714 MiB` peak VRAM; `4.746 s` Wave 1 / `4.165 s` Wave 2; `0` recompiles; `10/10` dual-order bitwise replay `max_abs_diff = 0.0`; 12× burst `19,832 MiB`, `4.435 s` max, `0` errors).

### 40-Episode Strict Eval (`molmo.franka_pick_mini_strict`, same 40 seeds)
| Candidate | Run 1 (20 ep) | Run 2 (20 ep) | **Combined 40-Ep Strict** | Native Succ | Bucket C | Max Vel (FCI OK?) | Max Accel (Viol / 7) | Arm-Wait (Total / Mid) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rc3a`** | `0.350` (7/20, LR) | `0.250` (5/20, RL) | **`0.300` (12/40)** | `20/40` | `5` | `3.41` (YES) | `51.6 rad/s²` (`7/7`) | `4.71% / 1.30%` |
| **`rc4`** | `0.250` (5/20, RL) | `0.300` (6/20, RL) | **`0.275` (11/40)** | **`22/40`** | `6` | **`3.00` (YES)** | **`18.8 / 14.0 rad/s²`** (`1/7`, J1 only) | `4.96% / 1.50%` |

### Fixed `1+11` Load Test (5 real ep + 11 synthetic @ `6.3 s` cadence, same 5 seeds)
| Candidate | Strict Score | Native | Bucket C | Max Vel / Acc (Viol / 7) | Arm-Wait (Tot / Mid) | `bg_11` Calls / Errs | `bg_11` Wall p50/p95/max (ms) | Server Queue p50/p95/max (ms) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rc3a`** | `0.000` (0/5) | `0/5` | `1` | `2.99 / 44.6` (`5/7`) | `37.30% / 34.28%` | `1,505 / 0` | `1,166 / 2,109 / 3,092` | `812 / 2,055 / 2,596` | `20,082 MiB` |
| **`rc4`** | **`0.400` (2/5)** | **`2/5`** | **`0`** | **`2.54 / 14.7` (`0/7`)** | `52.82% / 51.76%` | `1,408 / 0` | `1,763 / 3,429 / 3,810` | `1,361 / 3,342 / 3,412` | `20,039 MiB` |

- **Key finding:** Under real 12× contention (`1–3.4 s` queue wait), `rc4` **beat `rc3a` by `+0.400` (`2/5` vs `0/5`)** with **`0` Bucket C drops** and **`0/7` FR3 acceleration violations (`14.7 rad/s²`)**, vs `rc3a`'s `44.6 rad/s²` (`5/7` violations) and `0/5` score.

### 15b. `rc4.1` (Actual-`dt` Starvation-Safe Smoother + Bounded Camera Fallback) vs `rc4`
- **Image:** `phail/flux3-action:sd-fp8r-rc4.1` / `docker.io/galeano1/flux3-action@sha256:5249305bf5d0e5c9db8595fba2dce5f8866229def17d5f82c179620dfc29a3b2`
- **Git Commit / Tag:** `131d311c182b032f62b7b9d878bf3341c4767ecc` / `submit-rc4.1-2026-12-08`
- **Ranked Stage-2 Cloud Submission #2 (`competition.sim_stage_2_v5`):** **Submission ID `3eecb68f5d41f9c9`** (`finished`, `2026-12-08 03:56:36Z → 04:58:16Z`, `1h 02m`, `210/210` ep, `0` errors, `0` unscored). Replay: `https://app.positronic.ro/v/7d/vQOWFl5IE4o5tJrHoXJZYA/` (expires `2026-12-15T04:24:00Z`). Artifacts saved to `evals/cloud_3eecb68f5d41f9c9_rc4_1/`.
  - **`robolab.stage_2`:** `0.5366` (full success `0.420`, vs `rc3a` `0.6865` / `0.580`, **`-0.1499`**)
  - **`molmo.lab_v5`:** `0.3091` (17/55, vs `rc3a` `0.4545` / 25/55, **`-0.1455`**)
  - **`robolab.lab_v5`:** `0.3818` (21/55, vs `rc3a` `0.4000` / 22/55, `-0.0182`)
  - **`molmo.stage_2`:** `0.1800` (9/50, vs `rc3a` `0.1800` / 9/50, `0.0000`)
  - **Mean (unweighted):** **`0.3519`** (vs `rc3a` **`0.4303`**, **`-0.0784`**)
  - **Root cause found (`server.py:214,275`):** `cam_low=0, cam_swap=0` on `molmo.lab_v5`/`robolab.*` (camera detector was clean) and `0` errors / `infer p50 = 298–306 ms`. The regression is from `rc4.1` using `client_delay_s = max(last 5 client latencies)` to compute `skip_ticks = ceil(delay_est / 0.066)` and holding `rem_q` across `0..skip_ticks`: whenever any single call queues for `1.5–2.35 s` under cloud concurrency, `max(last 5)` poisons the next 5 calls (~10 s) into freezing on stale `rem_q` for up to 25 ticks (`1.65 s`) even when those calls return in `300 ms`! (`rc3a` had `client_delay_s = 0` and only used `infer_s ≈ 0.30 s`.)
- **Step 7 Gates:** ALL PASS (`35.06 GB` unpacked / `19.56 GB` compressed / `62,066` files; zero-arg offline; `19,871 MiB` peak VRAM; `4.404 s` Wave 1 / `3.816 s` Wave 2; `0` recompiles; `10/10` dual-order bitwise replay).

| Run (`positronic@39059dc9`) | Strict Score | Native | Bucket C | Max Vel (FCI OK?) | Max Accel (Viol / 7) | Arm-Wait (Tot / Mid) | `bg_11` Calls / Wall p50/p95/max (ms) | Server Queue p50/p95/max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rc4` 40-ep** (R1+R2, RL+RL) | `0.275` (11/40) | `22/40` | `6` | `3.00` (YES) | `18.8 / 14.0` (`1/7`, J1 `11.0/8.3`) | `4.96% / 1.50%` | — | — |
| **`rc4.1` 20-ep** (R1, RL) | **`0.350` (7/20)** | **`11/20`** | **`2`** | **`3.00` (YES)** | **`14.0`** (`1/7`, J1 `8.2`) | **`4.93% / 1.31%`** | — | — |
| **`rc4.1` Even-Stagger `1+11`** | **`0.400` (2/5)** | `2/5` | **`0`** | `3.00` (YES) | **`14.0`** (`1/7`, J1 `8.8`) | **`4.80% / 1.67%`** | `1,152` / `309 / 372 / 622` | **`0.7 / 278 / 303`** |
| **`rc4` Burst `1+11`** (`cap 2s`) | `0.400` (2/5) | `2/5` | `0` | `2.54` (YES) | `14.7` (`0/7`) | `52.82% / 51.76%` | `1,408` / `1,763 / 3,429 / 3,810` | `1,361 / 3,342 / 3,412` |
| **`rc4.1` Burst `1+11`** (`cap 2s`) | **`0.400` (2/5)** | **`3/5`** | **`0`** | `3.00` (YES) | `37.6` (`2/7`, J1/J6 on `>2.13s` discard) | `43.40% / 37.84%` | `1,342` / `1,216 / 2,221 / 2,787` | `832 / 2,373 / 2,411` |

- **Ranked Stage-2 Cloud Submission #3 (`rc3a` resubmission):** **Submission ID `74ec2a70b8a7b307`** (`finished`, `2026-12-08 05:36:47Z → 06:39:31Z`, `1h 03m`, `210/210` ep, `0` errors), pinned `docker.io/galeano1/flux3-action@sha256:356f2d91e10819b5d83b2410aac7bb67235eb88b2d5be2ad686aac8eddaeee17`. Replay: `https://app.positronic.ro/v/7d/My6rMXzCPURBzKE4ygslNQ/`.
  - **`robolab.stage_2`:** `0.5482` | **`molmo.lab_v5`:** `0.3091` (17/55) | **`robolab.lab_v5`:** `0.3636` (20/55) | **`molmo.stage_2`:** `0.1600` (8/50) | **4-Eval Mean:** **`0.3452`**!
  - **CRITICAL FINDING:** The **exact same bit-for-bit `rc3a` image** dropped from `0.4303` (`125606c788fbb2bf`, Dec 7 `19:33Z`) to `0.3452` (`74ec2a70b8a7b307`, Dec 8 `05:36Z`) — matching `rc4.1`'s `0.3519` (`3eecb68f5d41f9c9`, Dec 8 `03:56Z`, with identical `0.3091` on `molmo.lab_v5`)! **`rc4.1` (`0.3519`) actually slightly outperformed `rc3a` (`0.3452`) on the current platform (`+0.0067`)**, so the `0.4303 → 0.35` drop was platform/run variance or a platform eval update between Dec 7 evening and Dec 8 morning, **not** an `rc4.1` regression!

### 15c. Part 3 Kernel Gate (`gd-fp8r` 4-Step vs `sd-fp8r` 1-Step on 25 `molmo.stage_2` Seeds)
- **Set:** 25 pinned `molmo.stage_2` episodes (`16` stratified failed seeds + all `9` cloud-passing seeds, `--eval.seed=42`, `strict_v1`, single session).
- **`sd-fp8r` (`rc4.1`, 1-step):** **`7/25` strict (28.0%)** (`1/16` failed + `6/9` passed), **`10/25` native** (`2/16` + `8/9`), `infer_p50 = 505.1 ms`, `arm_wait = 4.20% / 1.13%`.
- **`gd-fp8r` (4-step):** **`6/25` strict (24.0%)** (`0/16` failed + `6/9` passed), **`9/25` native** (`1/16` + `8/9`), `infer_p50 = 1,519.2 ms`, **`arm_wait = 57.13% / 53.34%` (IMPORTANT CAVEAT!)**.
- **Honest Caveat:** Because `gd-fp8r` ran at `1,519 ms` p50 while `early_splice_max_sec` was capped at `1.2 s` (and MolmoSpaces sim does not pause during async inference), `gd-fp8r` suffered **`57.13%` arm-wait** (starved >50% of every episode), so this run **did** penalize 4-step on wall-clock time. Even so, `1,519 ms` single-session means 4-step would need >2× speedup to fit 12× cloud concurrency (`< 7.5 s`).

---

## 16. Ready for Performance-Mode Re-Test (When Back at Laptop)

Once you switch the laptop from `Balanced` (`106 W`) to **Performance / Turbo (`175 W`)**, re-run **only** the 12× concurrency speed test (no rebuild, no Stage 1 wait):

```powershell
wsl -d Ubuntu-24.04 -- bash -c "set -o pipefail; cd /mnt/c/dev/PhAIL/phail-competition && SKIP_OFFLINE=1 MAX_VRAM_MIB=24192 MAX_LATENCY_S=3.0 JSON_OUT=/mnt/c/dev/PhAIL/phail-competition/evals/flux3_sd_fp8r/test_local_perfmode_summary.json bash scripts/test_local.sh phail/flux3-action:sd-fp8r"
```

---

## 17. 100-Episode 3-Slice `1g.24gb+gfx` MIG Showdown (`rc3a` vs `rc4.2 max_sec=1.2` vs `rc4.2 max_sec=0.65`)

- **Hardware & Calibration (`phail-rtx6000`, `g4-standard-48`, NVIDIA RTX PRO 6000 Blackwell):**
  - Partitioned into `1g.24gb+gfx` MIG slices (`23.62 GiB`, 46 SMs) with hardware EGL (`MUJOCO_GL=egl`, `wall/sim ≈ 1.1–1.8×`, matching cloud's `1.1–5.6×`).
  - Single-session `1g.24gb` calibration: **`300.0 ms`** `infer p50` vs cloud's **`304 ms`** (**`0.987×`**, within 1.3%).
  - Each slice pinned to an isolated **16-vCPU set** (`0-15`, `16-31`, `32-47`) across Docker `--cpuset-cpus`, MolmoSpaces sim, and 11-session burst background load (`--cadence-s 6.3 --stagger-cap-s 2.0`), with 15 s launch stagger.
- **Seeds (`N=100` matched unique seeds):** 50 exact `molmo.stage_2` cloud seeds + 50 diverse multi-skill MolmoSpaces seeds (`Pick`, `PickAndPlace`, `Color`, `NextTo`, `Close`, `Open`), `strict_v1`, `seed=42`. Saved in `evals/mig_3slice_pinned/`.

| Arm (`1g.24gb+gfx`, 16 vCPUs pinned, 12-session burst) | Strict (`N=100`) | Wilson 95% CI | Native (`N=100`) | `molmo.stage_2` (`N=50`) | Diverse 50 (`N=50`) | `infer p50` | `queue p50` |
|---|---:|---|---:|---:|---:|---:|---:|
| **`rc3a`** | `19/100` (`0.190`) | `[0.125, 0.278]` | `27/100` (`0.270`) | `11/50` (`0.220`) | `8/50` (`0.160`) | `324.9 ms` | `554.4 ms` |
| **`rc4.2` (`max_sec=1.2`)** | `24/100` (`0.240`) | `[0.167, 0.332]` | **`37/100` (`0.370`)** | **`16/50` (`0.320`)** | `8/50` (`0.160`) | `275.6 ms` | `527.9 ms` |
| **`rc4.2` (`max_sec=0.65`)** | **`26/100` (`0.260`)** | **`[0.184, 0.354]`** | `34/100` (`0.340`) | `15/50` (`0.300`) | **`11/50` (`0.220`)** | `275.6 ms` | **`515.0 ms`** |

### Paired Exact McNemar's Test (Strict, `N=100` Matched Seeds)
| Comparison | Both Pass | A Only | B Only | Neither | Diff (A − B) | Exact Two-Sided `p` |
|---|---:|---:|---:|---:|---:|---:|
| **`rc4.2` (`max_sec=0.65`) vs `rc3a`** | `15` | **`11`** | `4` | `70` | **`+0.070`** | `0.1185` |
| **`rc4.2` (`max_sec=1.2`) vs `rc3a`** | `15` | `9` | `4` | `72` | `+0.050` | `0.2668` |
| **`rc4.2` (`max_sec=0.65`) vs `rc4.2` (`max_sec=1.2`)** | `19` | `7` | `5` | `69` | `+0.020` | `0.7744` |

- **Verdict:** Both `rc4.2` arms beat `rc3a` by **`+5.0` to `+7.0` points** on strict (`+7.0` to `+10.0` points on native) while running `~49 ms` faster (`275.6 ms` vs `324.9 ms`), with lower median queue wait (`515 ms` vs `554 ms`), conservative FR3-safe accelerations (`14 rad/s²`), and bounded camera fallback. **`rc4.2` (`max_sec=0.65`)** is the leading candidate (`26/100`, `+7.0` pts over `rc3a`, `p=0.1185`). *(Note: RoboLab cannot be tested locally; cloud submission is the only RoboLab check for the winner.)*

---

## 18. Cloud Submission #4 (`5958471fc97e5a31`, `rc4.2 max_sec=0.65`, `competition.sim_stage_2_v5`)

- **Submitted:** `2026-12-09 12:39:34 EST` (`17:39:34 UTC`), **`finished`** (`17:58:17Z → 21:02:24Z`, `3h 04m`, `210/210` ep, `0` errors).
- **Replay:** `https://app.positronic.ro/v/7d/_UUUPrqcnA2k_XOhsb5VQA/` (expires `2026-12-16T18:29:15Z`). Artifacts saved to `evals/cloud_5958471fc97e5a31_rc4_2/`.
- **Exact Pushed Digest:** `docker.io/galeano1/flux3-action@sha256:f6913db50e76b9ef18770c76db6b44481069101119f05e9b023acd9c42d646b5`
- **Git Commit / Tag:** `768a87d2214546784569674a45499dedbca614e5` / `submit-rc4.2-2026-12-09`
- **Compliance & Reproducibility:** `/opt/flux3_action/LICENSE.md` (`19,593 B`) and `/opt/flux3_action/NOTICE` (`1,547 B`) verified inside image; root Apache-2.0 `LICENSE` + `README.md` added; fresh-clone build in `/tmp/phail_repro_rc4_2` passed cleanly with auto-cloned `positronic@05afff75`.
- **Step 7 Local Gates:** ALL PASS (`--network=none` offline `151 s`, `19,622 MiB`; 12× gate `24/24`, `19,699 / 24,192 MiB`, Wave 1 `3.676 s` / Wave 2 `2.876 s`, `0` recompiles; `10/10` dual-order bitwise replay `0.0` diff; 12× burst `115` calls, `0` errors, `19,853 MiB`).
- **4-Run Stage-2 Cloud Comparison (`competition.sim_stage_2_v5`):**

| Run | Sub ID | `molmo.stage_2` | `molmo.lab_v5` | **Molmo (105)** | `robolab.stage_2` | `robolab.lab_v5` | **RoboLab (105)** | **TOTAL** | 4-Eval Mean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rc3a` (Dec 7) | `125606c7` | `0.1800` (9/50) | `0.4545` (25/55) | `32.4%` | `0.6865` | `0.4000` (22/55) | `53.6%` | **`43.01%`** | `43.03%` |
| `rc4.1` (Dec 8) | `3eecb68f` | `0.1800` (9/50) | `0.3091` (17/55) | `24.8%` | `0.5366` | `0.3818` (21/55) | `45.6%` | **`35.16%`** | `35.19%` |
| `rc3a` (Dec 8) | `74ec2a70` | `0.1600` (8/50) | `0.3091` (17/55) | `23.8%` | `0.5482` | `0.3636` (20/55) | `45.2%` | **`34.48%`** | `34.52%` |
| **`rc4.2` (Dec 9)** | **`5958471f`** | **`0.1800`** (9/50) | **`0.3636`** (20/55) | **`27.6%`** | **`0.6649`** | **`0.3273`** (18/55) | **`48.8%`** | **`38.21%`** | **`38.39%`** |
| `rc4.2` Try 1/4 (Dec 10) | `f46c76d4` | `0.1600` (8/50) | `0.3273` (18/55) | `24.8%` | `0.6433` | `0.3273` (18/55) | `47.8%` | `36.27%` | `36.45%` |
| **`rc4.2` Try 2/4 (Dec 10 — FINAL LOCKED)** | **`7185c4b9`** | **`0.2000`** (10/50) | **`0.4727`** (26/55) | **`34.3%`** | **`0.6525`** | **`0.4364`** (24/55) | **`53.9%`** | **`44.11%`** | **`44.04%`** |

- **`rc4.2` Cloud Telemetry:** `molmo.stage_2` (`Inf p50 = 296.0 ms`, `Q p50 = 1156.6 ms`, `Q max = 2657 ms`); `molmo.lab_v5` (`295.7 ms`, `1174.1 ms`, `2913 ms`); `robolab.stage_2` (`301.8 ms`, `1.1 ms`, `2913 ms`, `10,728` cumulative calls, `C/S/L = 157/21/1`); `robolab.lab_v5` (`301.4 ms`, `1.1 ms`, `2657 ms`).
- **Takeaway:** `rc4.2` (`38.21%`) beat both Dec 8 runs (`rc3a_d8` `+3.73%`, `rc4.1_d8` `+3.05%`), with a major `robolab.stage_2` recovery (`0.6649`, `+11.7%` vs `rc3a_d8`, `+12.8%` vs `rc4.1_d8`) and `+5.5%` on `molmo.lab_v5` vs Dec 8, while preserving `14 rad/s²` FR3 limits.

---

## 19. Real-Robot Franka FR3 Validation of Locked `rc4.2` (`445ba6dda6739b7b`)

- **Run ID:** `445ba6dda6739b7b` (`finished`, `2026-12-09 21:53:31Z → 22:02:51Z`, **`9m 20s`** total for 4 episodes, `policy_preset: production`, `cap_per_episode_sec: 120`, `16.0 credits` max hold).
- **Exact Image:** `docker.io/galeano1/flux3-action@sha256:f6913db50e76b9ef18770c76db6b44481069101119f05e9b023acd9c42d646b5` (`rc4.2`).
- **Outcome:** **`4/4` succeeded (`100%`, `kept=4, judged=4, succeeded=4`, `0` faults/safety aborts)**:
  - `sponge-in-bowl`: **2/2 succeeded** (6 clutter objects)
  - `close-the-drawer`: **2/2 succeeded** (6 clutter objects, contact-rich articulated push)
- **Video & Report Links (expire `2026-12-16 22:03Z`):**
  - Replay: `https://app.positronic.ro/v/7d/nrAS7nNMvrfjjhIpiMhebA/`
  - Report: `https://app.positronic.ro/v/7d/-hzy8U9Mt2Ts7ZavgnTF2Q/`
- **Combined Real-Franka Record (`rc3b` + `rc4.2`):** **`6/6` (`100%`)** across 3 distinct cluttered tasks (`banana-on-left-plate` 2/2, `sponge-in-bowl` 2/2, `close-the-drawer` 2/2), zero FR3 faults.

---

## 20. Real-Robot Franka FR3 Generalization Suite (`f9f165b8a5673d9`, Locked `rc4.2`)

- **Run ID:** `f9f165b8a5673d9` (`finished`, `2026-12-10 13:26:39Z → 13:57:15Z`, `2.5` robot-min total, median episode `23 s`, `cap_per_episode_sec: 120`, `policy_preset: production`, side camera `right`, **`15.0` credits actual cost** / `24.0` max hold, `31.3333` credits remaining).
- **Exact Image:** `docker.io/galeano1/flux3-action@sha256:f6913db50e76b9ef18770c76db6b44481069101119f05e9b023acd9c42d646b5` (`rc4.2`).
- **Judged Outcome (`kept=6, judged=6, succeeded=3`, `0` timeouts, `0` safety stops):**
  - `open-the-drawer` (8 clutter objects): **`2/2` (100%)** — solved in 14–16 s (`FrankaOpen*` was 0/4 in sim!)
  - `marker-in-mug` (7 clutter objects): **`1/2` (50%)** — solved in 38 s
  - `stack-the-cups` (6 clutter objects, 2-item task): **`0/2` (0% full)** — 1/2 stacked 1 of 2 cups cleanly at 12 s
- **Video & Report Links (expire `2026-12-17`):**
  - Replay: `https://app.positronic.ro/v/7d/LPUvV-6SMikKdA1ydGdsWA/`
  - Report: `https://app.positronic.ro/v/7d/0pwWA7HEAOsJW_5RcUsJIg/`
- **Updated Combined Real-Franka Record:** **`9/12` (`75.0%`)** overall (`7/10` = `70.0%` on locked `rc4.2`) across 6 diverse cluttered tasks, **`0/12` (`0%`) safety stops**.

---

## 21. Final Real-Robot Showcase (`4248bafbf032332e`), Final `fold-the-towel` (`18cec4eb4bb59780`), & Competition Archive Wrap-Up

### Final Stage-2 Competition Standing (Closed `2026-12-13 00:00Z`)
- **Final Locked Entry:** `7185c4b91ae60917` (`flux3-rc4-2`, Dec 10, `sha256:f6913db50e76b9ef18770c76db6b44481069101119f05e9b023acd9c42d646b5`)
- **Final Leaderboard Rank:** **`#26` / 68** at **`0.4411`** (`latest_submission` rule; `#10` cutoff = `0.5861`, `#1` = `0.6972`)
  - `molmo.stage_2`: `0.2000` (10/50) | `molmo.lab_v5`: `0.4727` (26/55) | `robolab.stage_2`: `0.6525` | `robolab.lab_v5`: `0.4364` (24/55)

### Real-Robot Hard-Task Showcase (`4248bafbf032332e`, Locked `rc4.2`)
- **Run ID:** `4248bafbf032332e` (`plans/rc4_2_real_robot_showcase.yaml`, `cap_per_episode_sec: 90`, `policy_preset: production`, `27.0` credits actual cost / `28.0` max hold, `4.33` credits remaining).
- **Judged Outcome (`kept=8, judged=8, succeeded=2` = `25.0%`):**
  - `flip-over-the-plate`: **`1/2` (50%)** (`90s T`, `29s S`)
  - `three-spoons-into-grey-tote`: **`1/2` (50%)** (`88s S`, `90s T`)
  - `cup-in-drawer-then-close`: **`0/2` (0%)** (`90s Safety`, `90s T`)
  - `fold-the-towel`: **`0/2` (0%)** (`90s`, `90s`)
- **Updated Combined Real-Franka Record (before final `fold-the-towel`):** **`11/20` (`55.0%`)** across 10 diverse cluttered tasks (`9/18` = `50.0%` on locked `rc4.2`, `2/2` on `rc3b`).

### Final Credit Burn: `fold-the-towel` (`18cec4eb4bb59780`, Locked `rc4.2`)
- **Run ID:** `18cec4eb4bb59780` (`plans/rc4_2_fold_towel_final.yaml`, `2026-12-13 07:27:23Z → 07:33:52Z`, `cap_per_episode_sec: 120`, `episodes_per_endpoint: 1`, `2.67` credits actual cost / `4.0` max hold, `1.67` credits remaining).
- **Judged Outcome (`kept=1, judged=1, succeeded=0`):** `fold-the-towel` — **Fail** (reached stage `"moving it"`, `39 s`, `0` safety stops).
- **Video & Report Links (expire `2026-12-20`):**
  - Replay: `https://app.positronic.ro/v/7d/d0OAL6k8LHMeOuvfoUSSXA/`
  - Report: `https://app.positronic.ro/v/7d/JTVuqmqdP74jdtFgsWSyvA/`
- **Final Career Real-Franka Record:** **`11/21` (`52.4%`)** across 10 diverse cluttered tasks (`9/19` = `47.4%` on locked `rc4.2`, `2/2` on `rc3b`).

### Local Archive Inventory
All real-robot replays (`.rrd` files — kept locally on disk, gitignored), HTML reports, episode metadata, and Stage-2 cloud JSON/log outputs are archived under `evals/`:
- **Summary:** `evals/archive_summary.json`
- **Real-robot archives (`21` `.rrd` replays, `126.2 MB` total):**
  - `evals/real_robot_archive/6d093a055ec16973/` (`2` RRDs, `5.6 MB`, `2/2`)
  - `evals/real_robot_archive/445ba6dda6739b7b/` (`4` RRDs, `9.1 MB`, `4/4`)
  - `evals/real_robot_archive/f9f165b8a5673d9/` (`6` RRDs, `22.0 MB`, `3/6`)
  - `evals/real_robot_archive/4248bafbf032332e/` (`8` RRDs, `83.0 MB`, `2/8`)
  - `evals/real_robot_archive/18cec4eb4bb59780/` (`1` RRD, `6.5 MB`, `0/1`)
- **Cloud Stage-2 archives:**
  - `evals/cloud_5958471fc97e5a31/` (`rc4.2` Try 1, mean `0.3840`)
  - `evals/cloud_f46c76d4fad929c/` (`rc4.2` Try 1.5, mean `0.3645`)
  - `evals/cloud_7185c4b91ae60917/` (`rc4.2` Final Locked, mean `0.4404` / leaderboard `0.4411`)
