#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
OUT_DIR="${REPO_ROOT}/evals/step7_candidate_rc3"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
IMAGE="phail/flux3-action:sd-fp8r-rc3"
PORT=18000

mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"

echo "================================================================"
echo "RC3-1: Build zero-arg candidate ($IMAGE: hardened cam + skip-aware smoother + Target 0)"
echo "================================================================"
bash scripts/build_flux3.sh variants/sd-fp8r "$IMAGE"
docker tag "$IMAGE" phail/flux3-action:sd-fp8r

echo "================================================================"
echo "RC3-2: Check image limits"
echo "================================================================"
bash scripts/check_image_limits.sh "$IMAGE" "${OUT_DIR}/image_limits.json"

echo "================================================================"
echo "RC3-3: Zero-arg offline start + 12x gate + 0 recompiles"
echo "================================================================"
MAX_VRAM_MIB=24192 MAX_LATENCY_S=4.84 JSON_OUT="${OUT_DIR}/test_local_zeroarg.json" \
  bash scripts/test_local.sh "$IMAGE"

CID=""
cleanup() {
  if [ -n "${CID:-}" ]; then
    docker rm -f "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
}
trap cleanup EXIT

start_rc3() {
  cleanup
  nvidia-smi --query-gpu=memory.used,memory.total,power.draw,enforced.power.limit --format=csv,noheader
  CID=$(docker run -d --rm --gpus device=0 --shm-size=8g --ipc=host -p "127.0.0.1:${PORT}:8000" "$@" "$IMAGE")
  local start_ts=$SECONDS
  local ready=false
  while [ $((SECONDS - start_ts)) -lt 600 ]; do
    local code
    code=$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' -m 5 -X POST "http://127.0.0.1:${PORT}/api/v1/keepalive" 2>/dev/null || true)
    if [ "$code" = "200" ]; then
      echo "Server ready in $((SECONDS - start_ts))s."
      ready=true
      break
    fi
    sleep 3
  done
  [ "$ready" = "true" ] || { echo "Server failed to start"; exit 1; }
}

echo "================================================================"
echo "RC3-4A: Target 0 OFF (FLUX_CPU_PREP_PIPELINE=0) 12x load baseline"
echo "================================================================"
start_rc3 -e FLUX_CPU_PREP_PIPELINE=0 -e FLUX_LOG_EVERY_CALLS=25
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 25 \
  --json-out "${OUT_DIR}/target0_off_burst12.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode bg --sessions 12 --cadence-s 6.3 --duration-s 25 \
  --json-out "${OUT_DIR}/target0_off_stage2_12.json"
docker logs --tail 40 "$CID" > "${OUT_DIR}/server_target0_off.log" 2>&1 || true

echo "================================================================"
echo "RC3-4B: Target 0 ON (zero-arg default) 12x load + Dual-Order + Determinism"
echo "================================================================"
start_rc3 -e FLUX_LOG_EVERY_CALLS=25
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 25 \
  --json-out "${OUT_DIR}/target0_on_burst12.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode bg --sessions 12 --cadence-s 6.3 --duration-s 25 \
  --json-out "${OUT_DIR}/target0_on_stage2_12.json"
"$POSITRONIC_PY" scripts/replay_dual_order_test.py --port "$PORT" --num-episodes 10 \
  --json-out "${OUT_DIR}/dual_order_replay.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode determinism --sessions 12 \
  --json-out "${OUT_DIR}/determinism.json"
docker logs --tail 40 "$CID" > "${OUT_DIR}/server_target0_on.log" 2>&1 || true
cleanup

echo "================================================================"
echo "RC3-5: Zero-arg strict MolmoSpaces eval (20 ep, positronic@39059dc9)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc3_strict"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc3_strict

echo "=== RC3 + TARGET 0 COMPLETE ==="
