#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export MUJOCO_GL="egl"
export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$HOME/molmospaces/assets}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$HOME/molmospaces/cache}"

REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
POSITRONIC_BIN="${HOME}/.local/bin/positronic"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
PORT=18000

cd "$REPO_ROOT"

echo "================================================================"
echo "1. rc3a Run 2 (20 ep on positronic@39059dc9 -> 40 ep total)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc3a_strict_run2"
bash scripts/eval_local.sh phail/flux3-action:sd-fp8r-rc3a molmo.franka_pick_mini_strict flux3_rc3a_strict_run2

CID=""
cleanup() {
  touch /tmp/phail_bg_stop 2>/dev/null || true
  if [ -n "${CID:-}" ]; then
    docker rm -f "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
}
trap cleanup EXIT

run_1_plus_11() {
  local tag="$1"
  local image="$2"
  local out_dir="${REPO_ROOT}/evals/load_1plus11_${tag}"
  rm -rf "$out_dir" /tmp/phail_bg_stop
  mkdir -p "$out_dir"
  cleanup
  echo "================================================================"
  echo "1+11 Load Test (${tag}: ${image}, 5 real ep + 11 synthetic @ 6.3 s)"
  echo "================================================================"
  nvidia-smi --query-gpu=memory.used,memory.total,power.draw,enforced.power.limit --format=csv,noheader
  CID=$(docker run -d --rm --gpus device=0 --shm-size=8g --ipc=host \
    -p "127.0.0.1:${PORT}:8000" -e FLUX_LOG_EVERY_CALLS=25 "$image")
  local start_ts=$SECONDS
  local ready=false
  while [ $((SECONDS - start_ts)) -lt 600 ]; do
    local code
    code=$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' -m 5 -X POST "http://127.0.0.1:${PORT}/api/v1/keepalive" 2>/dev/null || true)
    if [ "$code" = "200" ]; then
      echo "${tag} server ready in $((SECONDS - start_ts))s."
      ready=true
      break
    fi
    sleep 3
  done
  [ "$ready" = "true" ] || { echo "${tag} failed to start"; exit 1; }

  "$POSITRONIC_PY" "${REPO_ROOT}/scripts/load_test.py" \
    --port "$PORT" --mode bg --sessions 11 --cadence-s 6.3 --duration-s 2400 \
    --stop-file /tmp/phail_bg_stop \
    --json-out "${out_dir}/bg_11.json" \
    > "${out_dir}/bg_11.log" 2>&1 &
  local bg_pid=$!

  sleep 3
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
  echo "${tag} 1+11 finished (exit_code=${eval_ec})"
}

run_1_plus_11 "rc3a" "phail/flux3-action:sd-fp8r-rc3a"
run_1_plus_11 "rc3b" "phail/flux3-action:sd-fp8r-rc3b"

echo "=== RC3A vs RC3B 40-EP & 1+11 EVALUATION COMPLETE ==="
