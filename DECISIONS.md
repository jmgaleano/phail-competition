# Architecture & Strategy Decisions

Every key decision, its supporting evidence, and what concrete evidence would reverse it.

| Decision | Evidence | What Would Reverse It |
|---|---|---|
| **Committed to FLUX 3 Action DROID (`variants/sd-fp8r`, 1-step FP8r)** | Passes all local gates (`19.6 GiB` VRAM, `0` recompiles, `35.06 GB` unpacked, `19.56 GB` compressed, `4.11–4.37 s` 12× Wave 1 → `5.33–6.75 s` projected cloud MIG < `7.5 s`). Strong published RoboLab/real-DROID transfer; reaches `10/20` native & `0.250` strict on canonical `droid_3cam`. | Unfixable strict/real-robot accuracy gap vs `pi0.5` (`~39%` qualifying bar) OR organizer rejects FLUX Kommunity License v1.0 for competition use. |
| **Early splice (`FLUX_EARLY_SPLICE=1`) enabled by default** | Positronic `before_end` + `merge='observation'` + `DelayEstimate.max(5, 1.2)` cut arm-wait from `20.60–21.10%` (`17.7%` mid-ep) down to **`3.59–4.41%` total / `0.72–0.81%` mid-ep** (beating `< 5%` target, matching GR00T RTC `3.15% / 0.41%`) while passing the 12× gate (`4.113 s` max, `19,613 MiB`). | Hold analysis (Step 2) or 12-session load test (Step 1) showing early-splice chunk boundaries cause net lower strict success or unstable queue blowup under load. |
| **Canonical shoulder camera order (`[wrist, left, right]`) required via automatic once-per-session detector** | `droid_3cam` jumped **2.5×** (`0.100` → `0.250` strict, `8/20` → `10/20` native) when canonicalized. Cloud/sim shoulder order is an unseeded 50/50 coin flip per run (`molmo.py:162`), so hardcoding a static swap would fail 50% of runs. | Platform guarantees fixed canonical camera order across all sims and real robot (not true today). |
| **No multi-model router / environment dispatch** | Organizers explicitly interleave envs, hide env identity, and penalize/disadvantage multi-model dispatch. Single-model serving also preserves our 24 GB VRAM budget (`19.6 GiB` used). | Never reversed under current competition rules. |
| **`gd-fp8r` (4-step FP8r) parked** | ~4× slower DiT (`~1.0 s` single-call, `~12–16 s` serialized at 12× locally → exceeds `15 s` cloud hard timeout). | A verified kernel/serving speedup (e.g., FP8 attention + fused norm/quant + CPU/GPU pipelining) that makes 4-step fit comfortably under the 12-session load test and `< 10%` projected cloud arm-wait. |
| **Pruned BF16 `Qwen3-VL-4B` text encoder resident on GPU (`FLUX_TEXT_ENCODER_MODE=gpu`)** | Pruning unused `visual` tower + untied `lm_head` fits unquantized BF16 text encoder inside `19.6 GiB` total VRAM (`~17.8 GiB` container) with `40.7 ms` cache-miss latency, vs `cpu` mode timing out >3 s on 12 uncached concurrent prompts. | VRAM spikes approaching `24,192 MiB` under new features (fallback: `gpu_int8` W8A16). |
| **Micro-batching (`B > 1`) rejected** | `L=3,173` tokens at `B=1` already saturates FP8 Tensor Cores (`B=6` saves only `0.9%` per-item latency while adding `+6.2 GiB` VRAM, risking OOM on 24 GB MIG). | Model architecture change with much shorter sequence length (not applicable to FLUX 3 Action). |
| **Compact periodic server logging (one-line summary, not per-call)** | Cloud logs are capped at ~1.75 MB tail; per-call / per-miss logs waste tail budget during multi-hour evals. | Debugging a local failure (can temporarily enable `DEBUG` locally). |
| **Bounded camera-detector fallback (`max_votes=4`, `min_margin=0.15`, fallback=`swapped=False`)** | Stress-tested on 10 Positronic `phail.ai` real-robot episodes (`20/20` clean/dark/bright/warm/dark-desk/wood-desk/clutter, `16/20` extreme blue cast) + 120/120 MolmoSpaces sim + 3/3 `droid_100`. Hard-locking at `max_votes=4` prevents mid-episode stereo flips; if `|avg_margin| < 0.15` on an unseen finale station, defaulting to canonical stream-name order (`swapped=False`) is safest because stream names are guaranteed unchanged in finals. | Real-robot finale smoke test showing a station lighting/layout that needs a tuned threshold. |
| **Final entry lock-in target: Dec 12 midday (NO experimental submissions after lock-in)** | Close may be `00:00 UTC Dec 13` (`7:00 PM EST Dec 12`), and the **LAST** submission advances to finals (not leaderboard best). | Official organizer extension of the close deadline. |
| **Git commit tag + exact Docker image digest logged for every submitted image** | Organizers retain the final image and verify published open-source code against it. | Never reversed. |
| **Cloud rollout analysis uses intermediate stage labels (`reach`, `contact`, `control`) and post-hoc labeler precedence** | Post-hoc labelers override live operators; operator-only or missing labels must be flagged explicitly. | Never reversed. |

---

## Preserved Candidate Images & Exact Digests (No Cloud Submissions Yet)

> Note: `phail-competition/` git repo currently has no commits yet (`HEAD` unborn); before any cloud submission we will commit cleanly (zero secrets) and tag the exact commit matching the submitted image digest.

| Tag | Variant / Splice Mode | Built (EST) | Exact Local Docker Image Digest (`Id`) | Git Commit |
|---|---|---|---|---|
| `phail/flux3-action:sd-fp8r-rc1` | Auto-cam (`bot_white_x`) + `early_splice` (`observation`) | 2026-12-06 19:47 | `sha256:607060a2007db97588b8b28620cc1f9071e1e224bd9558511af27a79069bc930` | *(uncommitted working tree)* |
| `phail/flux3-action:sd-fp8r-rc2` | `rc1` + `SpliceSmoother` (`blend=5`, `observation`) | 2026-12-06 19:47 | `sha256:2c80f6ecbf3b405fbab710b9230eb0fbb10309f51ff53432834275db9ad1da8b` | *(uncommitted working tree)* |
| **`phail/flux3-action:sd-fp8r-rc3a`** | **SELECTED FIRST SUBMISSION CANDIDATE — Hardened cam (`robot_column`, 133/133) + skip-aware smoother (`merge='observation'`). 40-ep strict: `0.300` (12/40; LR `0.350`, RL `0.250`), Bucket C=5, arm-wait `4.71%/1.30%`.** | 2026-12-07 05:57 | **`sha256:356f2d91e10819b5d83b2410aac7bb67235eb88b2d5be2ad686aac8eddaeee17`** | Tag `submit-rc3a-2026-12-07` *(see file diff note below)* |

### Exact File Diffs: `submit-rc3a-2026-12-07` Working Tree vs. `phail/flux3-action:sd-fp8r-rc3a` Image
Because `rc3a` (`sha256:356f2d91...`) is submitted **as tested with zero rebuild**, four files in `policies/flux3-action/serving/` were edited on disk *after* `rc3a` was built (for `rc3b` and the Dec 7 office-hours camera-detector fallback):
- **Identical in `rc3a` and git tag:** `__init__.py`, `keys.py`, `native.py`
- **`camera_detector.py` (differs):** `rc3a` uses `ShoulderCameraVoter(min_votes=4)` (keeps sampling on low confidence); git tag has bounded `max_votes=4 / min_margin=0.15` canonical fallback (for `rc4`).
- **`recipe.py` (differs):** `rc3a` uses `merge={'start': 'observation'}`; git tag has `merge={'start': 'after_previous'}` (used in `rc3b`).
- **`splice_smoother.py` (differs):** `rc3a` uses skip-aware `skip_ticks` smoother anchored to `q_obs` on `prev_chunk`; git tag has `after_previous` `prev_chunk[-1]` smoother (used in `rc3b`).
- **`server.py` (differs):** `rc3a` defaults `FLUX_CPU_PREP_PIPELINE=1` and unbounded `ShoulderCameraVoter`; git tag defaults `FLUX_CPU_PREP_PIPELINE=0`.
| **`phail/flux3-action:sd-fp8r-rc3b`** | **Deferred for real-robot finale tuning — Hardened cam + `merge='after_previous'` + C1 FR3 smoother (`max_vel=2.16`, `max_acc=20.7`). 40-ep strict: `0.225` (9/40), Bucket C=8.** | 2026-12-07 07:26 | **`sha256:c6288f40c042efd7f90f31d67c4c8ab22d93404d3b85e88fd594ff1b1314b2e7`** | *(preserved locally)* |
