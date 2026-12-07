#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export MUJOCO_GL="egl"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$HOME/molmospaces/assets}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$HOME/molmospaces/cache}"

REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
OUT_DIR="${REPO_ROOT}/evals/step1_load_test"
POSITRONIC_BIN="${HOME}/.local/bin/positronic"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
IMAGE="phail/flux3-action:sd-fp8r"
PORT=18000

mkdir -p "$OUT_DIR"
rm -f /tmp/phail_bg_stop

CID=""
cleanup() {
  touch /tmp/phail_bg_stop 2>/dev/null || true
  if [ -n "${CID:-}" ]; then
    docker rm -f "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
}
trap cleanup EXIT

start_server() {
  local mode="$1"
  shift
  cleanup
  echo "=== GPU check before starting $mode ==="
  nvidia-smi --query-gpu=memory.used,memory.total,power.draw,enforced.power.limit --format=csv,noheader
  CID=$(docker run -d --rm --gpus device=0 --shm-size=8g --ipc=host \
    -p "127.0.0.1:${PORT}:8000" \
    "$@" \
    "$IMAGE" "$mode")
  echo "Started container $CID ($mode) on 127.0.0.1:${PORT}"
  local start_ts=$SECONDS
  local ready=false
  while [ $((SECONDS - start_ts)) -lt 600 ]; do
    if ! docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null | grep -q true; then
      echo "Container exited prematurely!"
      docker logs --tail 80 "$CID" || true
      exit 1
    fi
    local code
    code=$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' -m 5 -X POST "http://127.0.0.1:${PORT}/api/v1/keepalive" 2>/dev/null || true)
    if [ "$code" = "200" ]; then
      echo "Server ($mode) ready in $((SECONDS - start_ts))s."
      ready=true
      break
    fi
    sleep 3
  done
  [ "$ready" = "true" ] || { echo "Server failed to become ready"; exit 1; }
}

echo "================================================================"
echo "PHASE A: droid_3cam (FLUX_EARLY_SPLICE=1, FLUX_SWAP_SHOULDERS=1)"
echo "================================================================"
start_server droid_3cam -e FLUX_EARLY_SPLICE=1 -e FLUX_SWAP_SHOULDERS=1 -e FLUX_LOG_EVERY_CALLS=25

echo "--- 1a: Cross-session determinism (1 solo vs 1+11 concurrent) ---"
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode determinism --sessions 12 \
  --json-out "${OUT_DIR}/determinism_3cam.json"

echo "--- 1b: Stepped load at molmo.stage_2 cadence (6.3 s, 1->4->8->12) ---"
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode stepped --sessions 12 --cadence-s 6.3 --duration-s 25 \
  --json-out "${OUT_DIR}/stepped_stage2_3cam.json"

echo "--- 1c: 12 sessions at RoboLab cadence (10.1 s) ---"
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode bg --sessions 12 --cadence-s 10.1 --duration-s 30 \
  --json-out "${OUT_DIR}/robolab_12_3cam.json"

echo "--- 1d: Worst-case 12-session lab_v5 burst (2.0 s cadence, 30 s) ---"
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 30 \
  --json-out "${OUT_DIR}/burst_labv5_12_3cam.json"

echo "--- 1e: 1 real strict eval (molmo.franka_pick_mini_strict_smoke, 5 ep) + 11 synthetic (6.3 s cadence) ---"
rm -rf "${OUT_DIR}/real_plus_11_episodes" /tmp/phail_bg_stop
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode bg --sessions 11 --cadence-s 6.3 --duration-s 2400 \
  --stop-file /tmp/phail_bg_stop \
  --json-out "${OUT_DIR}/real_plus_11_bg.json" \
  > "${OUT_DIR}/real_plus_11_bg.log" 2>&1 &
BG_PID=$!

sleep 3
set +e
"$POSITRONIC_BIN" eval run \
  --eval=molmo.franka_pick_mini_strict_smoke \
  --policy=.remote \
  --policy.address.host=localhost \
  --policy.address.port="$PORT" \
  --output_dir="${OUT_DIR}/real_plus_11_episodes" \
  2>&1 | tee "${OUT_DIR}/real_plus_11_eval.log"
EVAL_EC=${PIPESTATUS[0]}
set -e

touch /tmp/phail_bg_stop
wait "$BG_PID" || true
echo "Real+11 eval exit_code=$EVAL_EC"

docker logs --tail 60 "$CID" > "${OUT_DIR}/server_3cam.log" 2>&1 || true

echo "================================================================"
echo "PHASE B: droid (2-cam, FLUX_EARLY_SPLICE=1) comparison"
echo "================================================================"
start_server droid -e FLUX_EARLY_SPLICE=1 -e FLUX_LOG_EVERY_CALLS=25

echo "--- 1f-1: droid 12 sessions at molmo.stage_2 cadence (6.3 s) ---"
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode bg --sessions 12 --cadence-s 6.3 --duration-s 25 \
  --json-out "${OUT_DIR}/stage2_12_droid.json"

echo "--- 1f-2: droid 12-session lab_v5 burst (2.0 s cadence, 25 s) ---"
"$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
  --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 25 \
  --json-out "${OUT_DIR}/burst_labv5_12_droid.json"

docker logs --tail 60 "$CID" > "${OUT_DIR}/server_droid.log" 2>&1 || true
cleanup
echo "=== Step 1 Load Test Complete ==="
