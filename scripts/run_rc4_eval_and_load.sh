#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export MUJOCO_GL="egl"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$HOME/molmospaces/assets}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$HOME/molmospaces/cache}"

REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
OUT_DIR="${REPO_ROOT}/evals/step7_candidate_rc4"
POSITRONIC_BIN="${HOME}/.local/bin/positronic"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
IMAGE="phail/flux3-action:sd-fp8r-rc4"
PORT=18000

mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"

python3 -m py_compile policies/flux3-action/serving/*.py

echo "================================================================"
echo "RC4-1: Build zero-arg rc4 (rc3a + plan_key exact FR3 smoother, merge=observation)"
echo "================================================================"
bash scripts/build_flux3.sh variants/sd-fp8r "$IMAGE"

echo "================================================================"
echo "RC4-2: Image limits + zero-arg offline start + 12x gate + 0 recompiles"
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
echo "RC4-3: Dual-Order Bitwise Replay + Cross-Session Determinism + 12x Burst"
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
echo "RC4-4: 40-ep strict eval on positronic@39059dc9 (Run 1 + Run 2)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc4_strict_run1" "${REPO_ROOT}/evals/flux3_rc4_strict_run2"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc4_strict_run1
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc4_strict_run2

run_1_plus_11_fixed() {
  local tag="$1"
  local img="$2"
  local out_dir="${REPO_ROOT}/evals/load_1plus11_${tag}_fixed"
  rm -rf "$out_dir"
  mkdir -p "$out_dir"
  echo "================================================================"
  echo "RC4-5: FIXED 1+11 Load Test (${tag}: ${img}, 5 real ep + 11 synthetic @ 6.3 s)"
  echo "================================================================"
  start_img "$img" -e FLUX_LOG_EVERY_CALLS=25
  # Note: start_img already ran cleanup AND rm -f /tmp/phail_bg_stop!
  "$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
    --port "$PORT" --mode bg --sessions 11 --cadence-s 6.3 --duration-s 2400 \
    --stop-file /tmp/phail_bg_stop \
    --json-out "${out_dir}/bg_11.json" \
    > "${out_dir}/bg_11.log" 2>&1 &
  local bg_pid=$!

  sleep 4
  set +e
  "$POSITRONIC_BIN" eval run \
    --eval=molmo.franka_pick_mini_strict_smoke \
    --policy=.remote \
    --policy.address.host=localhost \
    --policy.address.port="$PORT" \
    --output_dir="${out_dir}/episodes" \
    2>&1 | tee "${out_dir}/eval_run.log"
  local eval_ec=${PIPESTATUS[0]}
  set -e

  touch /tmp/phail_bg_stop
  wait "$bg_pid" || true
  docker logs --tail 80 "$CID" > "${out_dir}/server.log" 2>&1 || true
  cleanup
  echo "${tag} FIXED 1+11 finished (exit_code=${eval_ec})"
}

run_1_plus_11_fixed "rc4" "$IMAGE"
run_1_plus_11_fixed "rc3a" "phail/flux3-action:sd-fp8r-rc3a"

echo "=== RC4 GATE + 40-EP + FIXED 1+11 COMPLETE ==="
