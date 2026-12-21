# PhAIL Competition — FLUX 3 Action DROID (`sd-fp8r`) Policy Server

Offline-capable, 24 GB MIG-safe Docker policy image serving **FLUX 3 Action DROID (`variants/sd-fp8r`, 1-step FP8r)** over the Positronic session protocol (`v3`) for the Nebius × Positronic Physical AI Competition.

- **Technical Write-Up:** [WRITEUP.md](WRITEUP.md) — full architecture, MIG latency-trace methodology, cloud variance analysis, real Franka FR3 results (`11/21` across 10 cluttered tasks), and 7 negative results.
- **Final Stage-2 Submission:** `7185c4b91ae60917` (**`44.11%` Total**, Rank `#26` / 68)
- **Built Image Digest:** `docker.io/galeano1/flux3-action@sha256:f6913db50e76b9ef18770c76db6b44481069101119f05e9b023acd9c42d646b5` (tag `submit-rc4.2-2026-12-09`)
- **Full Logs & Metrics:** [RESULTS.md](RESULTS.md) · [DECISIONS.md](DECISIONS.md) · [FACTS.md](FACTS.md)

## Key Engineering Highlights
- **24 GB MIG fit (`~17.8 GiB` container / `~19.6 GiB` peak system VRAM):** Prunes the unused `Qwen3-VL-4B` vision tower (`~415M` params) and untied `lm_head`, keeping exact BF16 text encoding GPU-resident (`~40 ms` cache miss, `0` runtime `torch.compile` recompiles via fixed-length `80`-token prompt bucketing).
- **Automatic stereo shoulder-camera canonicalization (`camera_detector.py`):** Once-per-session geometric voter with bounded fallback (`max_votes=4`, `min_margin=0.15`, defaulting to canonical stream names) for randomized MolmoSpaces views and unseen real-robot finale stations.
- **Actual-`dt` FR3-safe chunk-splice smoother (`splice_smoother.py` + `rc4.2` delay estimation):** Uses Positronic `plan_key` executing prefix + per-call `queue_wait + infer + RTT` delay estimation (immune to transient cloud queue-spike poisoning), cosine splice blending (`blend=5`), and conservative Franka Research 3 velocity/acceleration limits (`14 rad/s²` vs `rc3a`'s `51.6 rad/s²`).
- **Anti-congestion early splice (`FLUX_EARLY_SPLICE_MAX_SEC=0.65`):** Keeps steady-state arm-wait `< 5%` while preventing request-rate amplification under 12-session cloud bursts.

## Reproducible Image Build

1. Accept the FLUX 3 Action model terms on Hugging Face (`black-forest-labs/flux-3-action-droid` and `black-forest-labs/flux-3-action-base`) and save a read-only HF token to `~/.hf_token`.
2. Build the exact submitted `linux/amd64` image (auto-clones `Positronic-Robotics/positronic` at the pinned commit `05afff75ff0abf2d0d7ee5769db05f61b7279e6a` into `reference/positronic/` if missing, and downloads all weights from Hugging Face at pinned revisions via Docker BuildKit secret mount):

```bash
bash scripts/build_flux3.sh variants/sd-fp8r phail/flux3-action:sd-fp8r-rc4.2
```

## Licensing & Attribution

- **Our code in this repository** (serving adapter, smoother, camera detector, build and evaluation scripts) is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
- **Model weights are NOT covered by Apache-2.0:** The **FLUX 3 Action DROID** and **FLUX 3 Action Base** weights downloaded from Hugging Face remain governed by the **FLUX Kommunity License v1.0** (Black Forest Labs Inc.). See [policies/flux3-action/NOTICE](policies/flux3-action/NOTICE) for full third-party attributions; both `/opt/flux3_action/LICENSE.md` and `/opt/flux3_action/NOTICE` are bundled verbatim inside the built Docker image.
