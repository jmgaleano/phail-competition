#!/usr/bin/env bash
set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
REPO_ROOT="/mnt/c/dev/PhAIL/phail-competition"
OUT_DIR="${REPO_ROOT}/evals/step7_candidate_rc2"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
IMAGE="phail/flux3-action:sd-fp8r-rc2"
PLATFORM_COMMIT="39059dc96554ca1afbe327bc445a01fb4c2b2ed4"
PORT=18000

mkdir -p "$OUT_DIR"
cd "$REPO_ROOT"

echo "================================================================"
echo "RC2-1: Build zero-arg submission candidate ($IMAGE = rc1 + smoother/limiter)"
echo "================================================================"
bash scripts/build_flux3.sh variants/sd-fp8r "$IMAGE"
docker tag "$IMAGE" phail/flux3-action:sd-fp8r

echo "================================================================"
echo "RC2-2: Check image limits (<50 GB comp, <55 GB unp, <3.3M files)"
echo "================================================================"
bash scripts/check_image_limits.sh "$IMAGE" "${OUT_DIR}/image_limits.json"

echo "================================================================"
echo "RC2-3: Zero-arg offline start + 12x gate + 0 recompiles"
echo "================================================================"
MAX_VRAM_MIB=24192 MAX_LATENCY_S=4.84 JSON_OUT="${OUT_DIR}/test_local_zeroarg.json" \
  bash scripts/test_local.sh "$IMAGE"

echo "================================================================"
echo "RC2-4: Zero-arg Sim Dual-Order Replay + Determinism + Burst"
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
    echo "Candidate rc2 server ready in $((SECONDS - start_ts))s."
    ready=true
    break
  fi
  sleep 3
done
[ "$ready" = "true" ] || { echo "Candidate rc2 failed to start"; exit 1; }

echo "--- RC2-4a: Sim Dual-Order Replay Test (BOTH shoulder-camera orders, 10 episodes) ---"
"$POSITRONIC_PY" scripts/replay_dual_order_test.py --port "$PORT" --num-episodes 10 \
  --json-out "${OUT_DIR}/dual_order_replay.json"

echo "--- RC2-4b: Cross-session determinism under 1+11 load ---"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode determinism --sessions 12 \
  --json-out "${OUT_DIR}/determinism.json"

echo "--- RC2-4c: 12-session burst load test ---"
"$POSITRONIC_PY" scripts/load_test.py --port "$PORT" --mode burst --sessions 12 --cadence-s 2.0 --duration-s 25 \
  --json-out "${OUT_DIR}/burst_12.json"

docker logs --tail 60 "$CID" > "${OUT_DIR}/server_replay.log" 2>&1 || true
cleanup

echo "================================================================"
echo "RC2-5: Apples-to-apples strict eval (20 ep) on SAME positronic (05afff75) as rc1"
echo "================================================================"
"$POSITRONIC_PY" -c "import importlib.metadata as m; d=m.distribution('positronic'); print('pre-upgrade positronic:', m.version('positronic'), d.read_text('direct_url.json'))" | tee "${OUT_DIR}/positronic_before.txt"
rm -rf "${REPO_ROOT}/evals/flux3_rc2_strict"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc2_strict
"$POSITRONIC_PY" scripts/analyze_arm_wait.py "${REPO_ROOT}/evals/flux3_rc2_strict/episodes" \
  > "${OUT_DIR}/arm_wait_rc2_05afff75.json"
cat "${OUT_DIR}/arm_wait_rc2_05afff75.json"

echo "================================================================"
echo "RC2-6: Upgrade local positronic to platform commit ${PLATFORM_COMMIT} & run confirmation eval"
echo "================================================================"
uv tool install --force "positronic @ git+https://github.com/Positronic-Robotics/positronic@${PLATFORM_COMMIT}"
"$POSITRONIC_PY" -c "import importlib.metadata as m; d=m.distribution('positronic'); print('post-upgrade positronic:', m.version('positronic'), d.read_text('direct_url.json'))" | tee "${OUT_DIR}/positronic_after.txt"
rm -rf "${REPO_ROOT}/evals/flux3_rc2_strict_39059dc9"
bash scripts/eval_local.sh "$IMAGE" molmo.franka_pick_mini_strict flux3_rc2_strict_39059dc9
"$POSITRONIC_PY" scripts/analyze_arm_wait.py "${REPO_ROOT}/evals/flux3_rc2_strict_39059dc9/episodes" \
  > "${OUT_DIR}/arm_wait_rc2_39059dc9.json"
cat "${OUT_DIR}/arm_wait_rc2_39059dc9.json"

echo "=== STEP 7 RC2 CANDIDATE GATE COMPLETE ==="
