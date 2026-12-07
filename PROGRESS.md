# Overnight Progress Log: FLUX 3 Action DROID

> Resume rule: Read this file top-to-bottom and continue from the first step not marked `[x]`.

## Current Status
- **Cloud Submissions Used:** `0` (strictly forbidden)
- **Round 2 (Camera-Swap & Early-Splice A/B):** COMPLETE (`flux3_sd_fp8r_3cam_both`: `0.250` strict, `4.41%` total / `0.81%` mid-ep arm-wait).
- **Master Queue Order:** `0 → 1 → 2 → 3 → 4 → 7`, then `1b → 1c → 5 → 6`.

## Master Queue Checklist
- [x] **R2-1..R2-4:** Round 2 camera-swap (`0.250`), early-splice (`3.59%` arm-wait), and combined (`0.250`, `4.41%` arm-wait) completed and logged in `RESULTS.md`.
- [x] **Step 0 (Housekeeping):** Created `FACTS.md`, `DECISIONS.md`, and switched `policies/flux3-action/serving/{native.py,server.py}` to compact periodic one-line latency/queue-wait logging (`GUARDRAILS.md` pending user text).
- [x] **Step 1 (Load Test + Cross-Session Determinism):** COMPLETE (`3/3` bitwise determinism `0.0` diff; `3.331 calls/s` 12× burst; `1+11` real strict eval `0.400` 2/5, `33.42%` arm-wait; `droid` vs `droid_3cam` identical latency/VRAM; **Kernel Plan Trigger FIRED** >10% projected cloud arm-wait — Target 0 & Target 1 proposed in `RESULTS.md`, awaiting OK; Step 1c 24/32 deferred due to no headroom).
- [x] **Step 2 (Hold Analysis + Config/Gripper Audit):** COMPLETE (`flux3_sd_fp8r_3cam_both` hit **`13/20` native**, `0/120` gripper oscillation; root cause of Bucket C is **9× chunk-splice acceleration spike `137 rad/s²`** + 2 splice-aligned releases; gripper trace, reset, `DROID_INFERENCE_SETTINGS`, and `sd-fp8r` vs `config.native.json` diff all verified).
- [x] **Step 3 (Version Check):** COMPLETE (`positronic 0.4.13` GitHub `05afff75` vs cloud `39059dc9` mismatch flagged; `MolmoSpaces 67acef9` exact match; `RoboLab` not installed locally).
- [x] **Step 4 (Camera Detector):** COMPLETE (`camera_detector.py` designed in `PLAN.md`, built, verified **120/120 = 100.0%** across both orders, `7.09 ms` once per session).
- [ ] **Step 4b & Step 7 (Real-Data Dual-Order Replay + Submission Candidate — DO NOT SUBMIT):** *In progress (`task-1250`)* — building `phail/flux3-action:sd-fp8r-rc1` with zero-arg `droid_3cam` + `FLUX_EARLY_SPLICE=1` + `FLUX_AUTO_CAMERA_ORDER=1` + compact logging, running full gate + 10-ep real-data dual-order bitwise replay + zero-arg 20-ep strict eval.
- [ ] **Step 1b (pi0.5 Baseline):** `positro/pi05-droid` on `molmo.franka_pick_mini_strict` (20 ep, Balanced).
- [ ] **Step 1c (Chunk Length 24/32):** Conditional on Step 1 clear throughput headroom.
- [ ] **Step 5 (Rendering Check):** `positronic eval timing-report` + WSL `d3d12` / `MUJOCO_GL` check.
- [ ] **Step 6 (Mixed Task Test):** `open`, `close`, relational tasks (`"next to"`, `"in or on"`), FLUX vs GR00T (10–20 ep each).
