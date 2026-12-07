# Organizer Updates & Competition Snapshot

> Captured from `https://competition.phail.ai/rules` on **2026-12-06**.

## Timeline
- **2026-10-18:** Sign-up opened
- **2026-10-26:** Stage 1 (MolmoSpaces) opened
- **2026-11-15 (23:59 UTC):** Stage 1 ended (mid-season winner: `syouya_tobita`)
- **2026-11-16:** Stage 2 opened (MolmoSpaces + RoboLab)
- **2026-12-13 (23:59 UTC):** **Final entries close** (last scored Stage-2 submission sent before close becomes final entry)
- **2026-12-15 to 2026-12-17:** Real-robot finale on Franka FR3 + Robotiq + 3× ZED cameras
- **2026-12-18:** Winners & final simulation board published

## Prizes (Credits Only)
| Place | Nebius GPU Credits | Positronic Eval Credits |
|---|---:|---:|
| 1st | \$10,000 | \$2,000 |
| 2nd | \$5,000 | \$1,000 |
| 3rd | \$2,500 | \$500 |
| Mid-season leader | \$1,500 | \$1,000 |
| Best open-source write-up (due 7 days post-close) | \$1,000 | \$500 |

## Critical Recent Changes (Nov 19 – Dec 4, 2026)
- **2026-12-04:** Daily submission limit raised to **3/day** (resets 00:00 UTC). Office hours on Monday **2026-12-07, 10:00–11:00 UTC** (`https://meet.google.com/oiw-rwgq-puk`). Active teams beating ≥1 baseline with an original policy get 30 Positronic platform credits.
- **2026-12-03:** Stage-2 board exclusively scores `competition.sim_stage_2_v5` (omitting `--eval` targets it; `competition.sim_stage_2` is refused). `positronic 0.4.13` includes `strict` local evals and `positronic eval download`.
- **2026-12-02:**
  - Both MolmoSpaces and RoboLab now send `descriptor = ""` (matching real DROID robot).
  - Platform may run **multiple copies** of a policy container concurrently (each on a `1g.24gb` slice, up to 12 sessions each mixing both sims).
  - Nov 27: 15 s per-call timer now starts **before** observation upload (JPEG frames strongly recommended).
  - Nov 27: MolmoSpaces lab tasks adjusted: gripper fully closed at ~0.90, joint torque bias removed, fork handle 9 mm collision shape, screwdriver rolling friction, container-insert tasks fail if container lifts > 3 cm.
  - Nov 26: Joint-delta commands now hold target until next command in both simulators.
  - Nov 25: RoboLab fails episode if arm state goes far outside range; MolmoSpaces standard tasks switched to `strict_v1` (must hold success for 1 s).
  - Nov 19–22: Both RoboLab and MolmoSpaces require `ee_frames` (`site: "gripper"`) in metadata if reading `robot_state.ee_pose` or outputting Cartesian commands.
- **2026-11-14 & 2026-11-07 (Real-Robot Generalization Findings):** Top MolmoSpaces-only teams scored 3% on real Franka (11% safety stops) vs 42% for public baselines (2% safety stops). Avoid overfitting to MolmoSpaces; optimize for fast, smooth, generalizable policies across MolmoSpaces, RoboLab, and real DROID hardware.
