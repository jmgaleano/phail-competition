#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
OUT_DIR="${REPO_ROOT}/evals/step7_candidate_rc3_final"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
IMAGE="phail/flux3-action:sd-fp8r-rc3"
PORT=18000

mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"

python3 -m py_compile policies/flux3-action/serving/*.py

echo "================================================================"
echo "1. Build zero-arg rc3 (after_previous C1 FR3 limits + hardened cam voter)"
echo "================================================================"
bash scripts/build_flux3.sh variants/sd-fp8r "$IMAGE"
docker tag "$IMAGE" phail/flux3-action:sd-fp8r

echo "================================================================"
echo "2. Image limits + zero-arg offline start + 12x gate + 0 recompiles"
echo "================================================================"
bash scripts/check_image_limits.sh "$IMAGE" "${OUT_DIR}/image_limits.json"
MAX_VRAM_MIB=24192 MAX_LATENCY_S=4.84 JSON_OUT="${OUT_DIR}/test_local_zeroarg.json" \
  bash scripts/test_local.sh "$IMAGE"

echo "================================================================"
echo "3. Zero-arg Dual-Order Bitwise Replay + Determinism + 12x Burst"
echo "================================================================"
CID=""
cleanup() {
  if [ -n "${CID:-}" ]; then
    docker rm -f "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
}
trap cleanup EXIT

nvidia-smi --query-gpu=memory.used,memory.total,power.draw,enforced.power.limit --format=csv,noheader
CID=$(docker run -d --rm --gpus device=0 --shm-size=8g --ipc=host -p "127.0.0.1:${PORT}:8000" "$IMAGE")
start_ts=$SECONDS
ready=false
while [ $((SECONDS - start_ts)) -lt 600 ]; do
  code=$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' -m 5 -X POST "http://127.0.0.1:${PORT}/api/v1/keepalive" 2>/dev/null || true)
  if [ "$code" = "200" ]; then
    echo "rc3 server ready in $((SECONDS - start_ts))s."
    ready=true
    break
  fi
  sleep 3
done
[ "$ready" = "true" ] || { echo "rc3 failed to start"; exit 1; }

"$POSITRONIC_PY" scripts/replay_dual_order_test.py --port "$PORT" --num-episodes 10 \
  --json-out "${OUT_DIR}/dual_order_replay.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode determinism --sessions 12 \
  --json-out "${OUT_DIR}/determinism.json"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 25 \
  --json-out "${OUT_DIR}/burst_12.json"
docker logs --tail 40 "$CID" > "${OUT_DIR}/server_gate.log" 2>&1 || true
cleanup

echo "================================================================"
echo "4. rc3 Run 1 (20 ep on positronic@39059dc9)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc3_strict_run1"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc3_strict_run1

echo "================================================================"
echo "5. rc3 Run 2 (20 ep on positronic@39059dc9 -> 40 ep total)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc3_strict_run2"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc3_strict_run2

echo "================================================================"
echo "6. rc2 Run 2 (20 ep on positronic@39059dc9 -> 40 ep total)"
echo "================================================================"
rm -rf "${REPO_ROOT}/evals/flux3_rc2_strict_39059dc9_run2"
bash scripts/eval_local.sh phail/flux3-action:sd-fp8r-rc2 molmo.franka_pick_mini_strict flux3_rc2_strict_39059dc9_run2

echo "=== ALL 40-EP RC3 & RC2 RUNS COMPLETE ==="
