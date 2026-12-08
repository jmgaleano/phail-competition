#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export MUJOCO_GL="egl"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$HOME/molmospaces/assets}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$HOME/molmospaces/cache}"

REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
OUT_DIR="${REPO_ROOT}/evals/step7_candidate_rc4_1"
POSITRONIC_BIN="${HOME}/.local/bin/positronic"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
IMAGE="phail/flux3-action:sd-fp8r-rc4.1"
PORT=18000

mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"

python3 -m py_compile policies/flux3-action/serving/*.py

echo "================================================================"
echo "RC4.1-1: Build zero-arg rc4.1 (actual-dt FR3 smoother + bounded cam fallback)"
echo "================================================================"
bash scripts/build_flux3.sh variants/sd-fp8r "$IMAGE"

echo "================================================================"
echo "RC4.1-2: Image limits + zero-arg offline start + 12x gate + 0 recompiles"
echo "================================================================"
bash scripts/check_image_limits.sh "$IMAGE" "${OUT_DIR}/image_limits.json"
MAX_VRAM_MIB=24192 MAX_LATENCY_S=4.84 JSON_OUT="${OUT_DIR}/test_local_zeroarg.json" \
  bash scripts/test_local.sh "$IMAGE"

CID=""
cleanup() {
  touch /tmp/phail_bg_stop 2>/dev/null || true
  if [ -n "${CID:-}" ]; then
    docker rm -f "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
}
trap cleanup EXIT

start_img() {
  local img="$1"
  shift
  cleanup
  rm -f /tmp/phail_bg_stop
  nvidia-smi --query-gpu=memory.used,memory.total,power.draw,enforced.power.limit --format=csv,noheader
  CID=$(docker run -d --rm --gpus device=0 --shm-size=8g --ipc=host -p "127.0.0.1:${PORT}:8000" "$@" "$img")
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
}

echo "================================================================"
echo "RC4.1-3: Dual-Order Bitwise Replay + Determinism + 12x Burst"
echo "================================================================"
start_img "$IMAGE"
"$POSITRONIC_PY" scripts/replay_dual_order_test.py --port "$PORT" --num-episodes 10 \
  --json-out "${OUT_DIR}/dual_order_replay.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode determinism --sessions 12 \
  --json-out "${OUT_DIR}/determinism.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 25 \
  --json-out "${OUT_DIR}/burst_12.json"
docker logs --tail 40 "$CID" > "${OUT_DIR}/server_gate.log" 2>&1 || true
cleanup

echo "================================================================"
echo "RC4.1-4: 20-ep strict eval on positronic@39059dc9 (verify 0/7 FR3 viol)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc4_1_strict_run1"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc4_1_strict_run1

echo "================================================================"
echo "RC4.1-5: Even-stagger 1+11 Load Test (5 real ep + 11 synthetic @ 6.3s)"
echo "================================================================"
LOAD_DIR="${REPO_ROOT}/evals/load_1plus11_rc4_1_staggered"
rm -rf "$LOAD_DIR"
mkdir -p "$LOAD_DIR"
start_img "$IMAGE" -e FLUX_LOG_EVERY_CALLS=25
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode bg --sessions 11 --cadence-s 6.3 --duration-s 2400 \
  --stop-file /tmp/phail_bg_stop \
  --json-out "${LOAD_DIR}/bg_11.json" \
  > "${LOAD_DIR}/bg_11.log" 2>&1 &
BG_PID=$!
sleep 4
set +e
"$POSITRONIC_BIN" eval run \
  --eval=molmo.franka_pick_mini_strict_smoke \
  --policy=.remote \
  --policy.address.host=localhost \
  --policy.address.port="$PORT" \
  --output_dir="${LOAD_DIR}/episodes" \
  2>&1 | tee "${LOAD_DIR}/eval_run.log"
EVAL_EC=${PIPESTATUS[0]}
set -e
touch /tmp/phail_bg_stop
wait "$BG_PID" || true
docker logs --tail 80 "$CID" > "${LOAD_DIR}/server.log" 2>&1 || true
cleanup
echo "RC4.1 even-stagger 1+11 finished (exit_code=${EVAL_EC})"
echo "=== RC4.1 GATES + 20-EP + STAGGERED 1+11 COMPLETE ==="
