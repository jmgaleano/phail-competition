#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export MUJOCO_GL="egl"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$HOME/molmospaces/assets}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$HOME/molmospaces/cache}"

REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
POSITRONIC_BIN="${HOME}/.local/bin/positronic"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
GD_IMAGE="phail/flux3-action:gd-fp8r-gate"
SD_IMAGE="phail/flux3-action:sd-fp8r-rc4.1"
PORT=18000

cd "$REPO_ROOT"

echo "================================================================"
echo "PART 3 (KERNEL GATE): Build gd-fp8r (4-step) image"
echo "================================================================"
bash scripts/build_flux3.sh variants/gd-fp8r "$GD_IMAGE"

# 25-episode molmo.stage_2 kernel-gate set:
#   - 16 stratified FAILED seeds (3 PickDroidMini, 3 PickHard, 3 PlaceDroidMini, 3 PlaceHard, 1 PlaceColor, 1 OpenDataGen, 1 OpenHard, 1 NextToHard)
#   -  9 ALL PASSED seeds from rc3a's cloud run (to verify 4-step doesn't regress passing episodes)
EP_PATHS='["molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/173","molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/574","molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/592","molmospaces-bench-v1/holodeck-objaverse/FrankaPickHardBench/FrankaPickHardBench_20260206_json_benchmark/295","molmospaces-bench-v1/holodeck-objaverse/FrankaPickHardBench/FrankaPickHardBench_20260206_json_benchmark/772","molmospaces-bench-v1/holodeck-objaverse/FrankaPickHardBench/FrankaPickHardBench_20260206_json_benchmark/1011","molmospaces-bench-v1/procthor-10k/FrankaPickandPlaceDroidMiniBench/FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark/280","molmospaces-bench-v1/procthor-10k/FrankaPickandPlaceDroidMiniBench/FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark/328","molmospaces-bench-v1/procthor-10k/FrankaPickandPlaceDroidMiniBench/FrankaPickandPlaceDroidMiniBench_20260111_json_benchmark/365","molmospaces-bench-v1/holodeck-objaverse/FrankaPickandPlaceHardBench/FrankaPickandPlaceHardBench_20260206_json_benchmark/0","molmospaces-bench-v1/holodeck-objaverse/FrankaPickandPlaceHardBench/FrankaPickandPlaceHardBench_20260206_json_benchmark/927","molmospaces-bench-v1/holodeck-objaverse/FrankaPickandPlaceHardBench/FrankaPickandPlaceHardBench_20260206_json_benchmark/659","molmospaces-bench-v2/procthor-objaverse/FrankaPickandPlaceColorHardBench/FrankaPickandPlaceColorHardBench_20260304_json_benchmark/17","molmospaces-bench-v1/ithor/FrankaOpenDataGenConfig/FrankaOpenDataGenConfig_20260123_json_benchmark/211","molmospaces-bench-v1/procthor-10k/FrankaOpenHardBench/FrankaOpenHardBench_20260206_json_benchmark/1544","molmospaces-bench-v2/procthor-objaverse/FrankaPickandPlaceNextToHardBench/FrankaPickandPlaceNextToHardBench_20260305_json_benchmark/29","molmospaces-bench-v1/holodeck-objaverse/FrankaCloseHardBench/FrankaCloseHardBench_20260206_json_benchmark/115","molmospaces-bench-v1/ithor/FrankaCloseDataGenConfig/FrankaCloseDataGenConfig_20260123_json_benchmark/445","molmospaces-bench-v1/ithor/FrankaCloseDataGenConfig/FrankaCloseDataGenConfig_20260123_json_benchmark/862","molmospaces-bench-v1/ithor/FrankaCloseHardBench/FrankaCloseHardBench_20260206_json_benchmark/628","molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/276","molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/561","molmospaces-bench-v1/procthor-10k/FrankaPickDroidMiniBench/FrankaPickDroidMiniBench_json_benchmark_20251231/895","molmospaces-bench-v2/procthor-objaverse/FrankaPickandPlaceColorHardBench/FrankaPickandPlaceColorHardBench_20260304_json_benchmark/79","molmospaces-bench-v2/procthor-objaverse/FrankaPickandPlaceNextToHardBench/FrankaPickandPlaceNextToHardBench_20260305_json_benchmark/319"]'

CID=""
cleanup() {
  if [ -n "${CID:-}" ]; then
    docker rm -f "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
}
trap cleanup EXIT

run_pinned_eval() {
  local tag="$1"
  local img="$2"
  local out_dir="${REPO_ROOT}/evals/kernel_gate_stage2_${tag}"
  rm -rf "$out_dir"
  mkdir -p "$out_dir"
  cleanup
  echo "================================================================"
  echo "KERNEL GATE: ${tag} (${img}) on 16 failed molmo.stage_2 seeds (single session, seed=42)"
  echo "================================================================"
  CID=$(docker run -d --rm --gpus device=0 --shm-size=8g --ipc=host -p "127.0.0.1:${PORT}:8000" "$img")
  local start_ts=$SECONDS
  local ready=false
  while [ $((SECONDS - start_ts)) -lt 600 ]; do
    local code
    code=$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' -m 5 -X POST "http://127.0.0.1:${PORT}/api/v1/keepalive" 2>/dev/null || true)
    if [ "$code" = "200" ]; then
      echo "Server ($img) ready in $((SECONDS - start_ts))s."
      ready=true
      break
    fi
    sleep 3
  done
  [ "$ready" = "true" ] || { echo "Server ($img) failed to start"; exit 1; }

  set +e
  "$POSITRONIC_BIN" eval run \
    --eval=.sim.molmo.benchmarks \
    --eval.episode_paths="$EP_PATHS" \
    --eval.seed=42 \
    --eval.success_profile=strict_v1 \
    --policy=.remote \
    --policy.address.host=localhost \
    --policy.address.port="$PORT" \
    --output_dir="${out_dir}/episodes" \
    2>&1 | tee "${out_dir}/eval_run.log"
  local ec=${PIPESTATUS[0]}
  set -e
  docker logs --tail 60 "$CID" > "${out_dir}/server.log" 2>&1 || true
  cleanup
  echo "Finished ${tag} (exit_code=${ec})"
}

run_pinned_eval "gd_fp8r_4step" "$GD_IMAGE"
run_pinned_eval "sd_fp8r_1step" "$SD_IMAGE"
echo "=== PART 3 KERNEL GATE COMPLETE ==="
