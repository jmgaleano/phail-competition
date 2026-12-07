#!/usr/bin/env bash
# Local offline pre-flight + 12x concurrency VRAM/latency harness for Positronic policy images.
#
# Usage:
#   bash scripts/test_local.sh <image> [extra container args...]
#
# Environment overrides:
#   MAX_VRAM_MIB=24192        # Competition 1g.24gb MIG slice ceiling (MiB)
#   MAX_LATENCY_S=15.0        # Competition per-call hard timeout (seconds)
#   WARMUP_TIMEOUT_S=600      # Startup/readiness timeout (seconds)
#   CONCURRENCY=12            # Simultaneous mock episodes
#   ROUNDS=2                  # Concurrent inference waves per session
#   AUTH_TOKEN_VALUE=test     # Bearer token passed as AUTH_TOKEN
#   JSON_OUT=""               # Optional path to save JSON benchmark summary
#   SKIP_OFFLINE=0            # Set to 1 to skip Stage 1 (--network=none) check
#
# What this script verifies:
#   1. Strict offline startup test under `--network=none` (zero egress, catches
#      /etc/hosts hostname traps), verifying:
#        - No capabilities + no-new-privileges + single GPU (`--gpus device=0`)
#        - Listens on 0.0.0.0:8000 or [::]:8000 (not loopback-only 127.0.0.1)
#        - POST /api/v1/keepalive with Bearer AUTH_TOKEN returns HTTP 200 and
#          JSON `{"alive_seconds": <int|null>}`
#        - No DNS / offline violations in container logs (ignoring harmless
#          albumentations check_version UserWarning per official docs)
#        - GPU VRAM stays <= MAX_VRAM_MIB (24,192 MiB) throughout warmup
#   2. 12x concurrent mock inference benchmark against localhost:8000 (with
#      --dns 127.0.0.1), logging peak VRAM (nvidia-smi) and p50/p95/p99/max
#      latency, failing fast if peak VRAM > 24,192 MiB or max latency > 15s.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE="${1:?usage: $0 <image> [extra container args...]}"
shift || true
EXTRA_ARGS=("$@")

MAX_VRAM_MIB="${MAX_VRAM_MIB:-24192}"
MAX_LATENCY_S="${MAX_LATENCY_S:-15.0}"
WARMUP_TIMEOUT_S="${WARMUP_TIMEOUT_S:-600}"
CONCURRENCY="${CONCURRENCY:-12}"
ROUNDS="${ROUNDS:-2}"
AUTH_TOKEN_VALUE="${AUTH_TOKEN_VALUE:-test}"
HOST_PORT="${HOST_PORT:-8000}"
JSON_OUT="${JSON_OUT:-}"
SKIP_OFFLINE="${SKIP_OFFLINE:-0}"
EXTRA_ENV_STR="${EXTRA_ENV:-}"
DOCKER_ENV_FLAGS=()
if [ -n "$EXTRA_ENV_STR" ]; then
  read -r -a _env_items <<< "$EXTRA_ENV_STR"
  for _kv in "${_env_items[@]}"; do
    DOCKER_ENV_FLAGS+=(-e "$_kv")
  done
fi

resolve_host_port() {
  local preferred="$1"
  local docker_ports
  docker_ports=$(docker ps --format '{{.Ports}}' 2>/dev/null || true)
  DOCKER_PORTS="$docker_ports" python3 - "$preferred" <<'PY'
import os, re, socket, sys
pref = int(sys.argv[1])
docker_ports = os.environ.get("DOCKER_PORTS", "")
docker_used = {int(m) for m in re.findall(r":(\d+)->", docker_ports)}
def is_free(p):
    if p in docker_used:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", p))
            return True
        except OSError:
            return False
if is_free(pref):
    print(pref)
else:
    for cand in range(18000, 18100):
        if is_free(cand):
            print(cand)
            sys.exit(0)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        print(s.getsockname()[1])
PY
}

# Locate Positronic's managed Python (from `uv tool install positronic`)
if [ -x "${HOME}/.local/share/uv/tools/positronic/bin/python" ]; then
  POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  POSITRONIC_PY="$(command -v python3)"
else
  echo "ERROR: Could not find Positronic Python or python3." >&2
  exit 1
fi

for tool in docker curl nvidia-smi; do
  command -v "$tool" >/dev/null 2>&1 || { echo "ERROR: Missing required tool: $tool" >&2; exit 1; }
done

CID_OFFLINE=""
CID_BENCH=""
cleanup() {
  [ -n "$CID_OFFLINE" ] && docker rm -f "$CID_OFFLINE" >/dev/null 2>&1 || true
  [ -n "$CID_BENCH" ] && docker rm -f "$CID_BENCH" >/dev/null 2>&1 || true
}
trap cleanup EXIT

query_vram_mib() {
  nvidia-smi --id=0 --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d '[:space:]'
}

check_vram_ceiling() {
  local vram="$1"
  local label="$2"
  if [ -n "$vram" ] && [ "$vram" -gt "$MAX_VRAM_MIB" ]; then
    echo "FAIL [$label]: GPU VRAM ${vram} MiB exceeded ceiling ${MAX_VRAM_MIB} MiB!" >&2
    return 1
  fi
  return 0
}

# Check /proc/net/tcp{,6} inside container for port 8000 (0x1F40).
# Returns: "wildcard" (0.0.0.0 / ::), "loopback" (127.0.0.1 / ::1 only), or "none".
port_bind_mode() {
  local cid="$1"
  docker exec "$cid" sh -c 'cat /proc/net/tcp /proc/net/tcp6 2>/dev/null || true' 2>/dev/null | awk '
    $4 == "0A" && ($2 ~ /:1F40$/) {
      if ($2 == "00000000:1F40" || $2 == "00000000000000000000000000000000:1F40" || $2 == "0000000000000000FFFF000000000000:1F40") {
        wild = 1
      } else if ($2 == "0100007F:1F40" || $2 == "00000000000000000000000001000000:1F40") {
        loop = 1
      } else {
        wild = 1
      }
    }
    END {
      if (wild) print "wildcard"
      else if (loop) print "loopback"
      else print "none"
    }'
}

validate_keepalive_json() {
  local body="$1"
  python3 - "$body" <<'PY'
import json, sys
raw = sys.argv[1]
try:
    obj = json.loads(raw)
    alive = obj["alive_seconds"]
except Exception:
    sys.exit(1)
sys.exit(0 if (alive is None or type(alive) is int) else 1)
PY
}

# Probe POST /api/v1/keepalive inside a --network=none container via an ephemeral
# busybox container attached to `--network=container:<cid>` (zero network egress).
probe_none_container() {
  local cid="$1"
  local resp
  resp=$(docker run --rm --network "container:$cid" busybox:latest sh -c \
    "printf 'POST /api/v1/keepalive HTTP/1.1\r\nHost: 127.0.0.1:8000\r\nAuthorization: Bearer ${AUTH_TOKEN_VALUE}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n' | nc -w 5 127.0.0.1 8000" \
    2>/dev/null || true)
  if [ -z "$resp" ]; then
    echo "SILENT"
    return 0
  fi
  python3 - "$resp" <<'PY'
import json, sys
raw = sys.argv[1]
head, _, body = raw.partition("\r\n\r\n")
if not body:
    head, _, body = raw.partition("\n\n")
status_line = head.splitlines()[0] if head else ""
parts = status_line.split()
code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
body_s = body.strip()
if "transfer-encoding: chunked" in head.lower():
    lines = body_s.splitlines()
    if len(lines) >= 2:
        body_s = "".join(lines[1::2]).strip()
if code == 200:
    try:
        alive = json.loads(body_s)["alive_seconds"]
        if alive is None or type(alive) is int:
            print(f"OK {body_s}")
            sys.exit(0)
    except Exception:
        pass
    print(f"BAD200 {body_s[:200]}")
elif code == 429 or code >= 500:
    print(f"COLD {code}")
elif code > 0:
    print(f"HTTP {code} {body_s[:200]}")
else:
    print("SILENT")
PY
}

echo "================================================================"
echo "Positronic Local Verification Harness"
echo "Image:         $IMAGE"
echo "VRAM ceiling:  ${MAX_VRAM_MIB} MiB"
echo "Call ceiling:  ${MAX_LATENCY_S} s"
echo "Concurrency:   ${CONCURRENCY} sessions x ${ROUNDS} waves"
echo "================================================================"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "ERROR: Image '$IMAGE' not found locally. Pull or build it first." >&2
  exit 1
fi
IMG_SIZE_BYTES=$(docker image inspect -f '{{.Size}}' "$IMAGE")
echo "Local image virtual size (docker inspect): $((IMG_SIZE_BYTES / 1000 / 1000 / 1000)) GB ($IMG_SIZE_BYTES bytes)"

# ------------------------------------------------------------------------------
# Stage 1: Strict Offline Container Test (--network=none)
# ------------------------------------------------------------------------------
OFFLINE_PEAK_VRAM=0
OFFLINE_WARMUP_S=0

if [ "$SKIP_OFFLINE" != "1" ]; then
  echo ""
  echo "[Stage 1/2] Running strict offline container test (--network=none)..."

  DOCKER_OS=$(docker info -f '{{.OperatingSystem}}' 2>/dev/null || echo "unknown")
  if [ "$DOCKER_OS" != "Docker Desktop" ] && [ -f "$REPO_ROOT/reference/positronic/docker/test_policy_image.sh" ]; then
    echo "  (Note: native Docker Engine detected; official script also supported via reference/positronic/docker/test_policy_image.sh --gpu)"
  fi

  CID_OFFLINE=$(docker run -d \
    --network=none \
    --cap-drop ALL \
    --security-opt no-new-privileges \
    --gpus device=0 \
    -e "AUTH_TOKEN=${AUTH_TOKEN_VALUE}" \
    -e "TORCH_LOGS=recompiles" \
    "${DOCKER_ENV_FLAGS[@]}" \
    "$IMAGE" "${EXTRA_ARGS[@]}")

  start_ts=$SECONDS
  passed_offline=false
  offline_result=""

  while :; do
    vram=$(query_vram_mib || true)
    if [ -n "$vram" ]; then
      [ "$vram" -gt "$OFFLINE_PEAK_VRAM" ] && OFFLINE_PEAK_VRAM="$vram"
      check_vram_ceiling "$vram" "Stage 1 offline warmup" || {
        docker logs --tail 30 "$CID_OFFLINE" 2>&1 || true
        exit 1
      }
    fi

    running=$(docker inspect -f '{{.State.Running}}' "$CID_OFFLINE" 2>/dev/null || echo "false")
    if [ "$running" != "true" ]; then
      offline_result="FAIL: server exited prematurely"
      break
    fi

    elapsed=$((SECONDS - start_ts))
    if [ "$elapsed" -ge "$WARMUP_TIMEOUT_S" ]; then
      offline_result="FAIL: no keepalive answer within ${WARMUP_TIMEOUT_S}s"
      break
    fi

    bind_mode=$(port_bind_mode "$CID_OFFLINE" || echo "none")
    if [ "$bind_mode" = "loopback" ]; then
      offline_result="FAIL: server listens only on 127.0.0.1/::1 (must bind 0.0.0.0:8000)"
      break
    elif [ "$bind_mode" = "wildcard" ]; then
      probe=$(probe_none_container "$CID_OFFLINE")
      case "$probe" in
        OK*)
          OFFLINE_WARMUP_S="$elapsed"
          offline_result="PASS: ${probe#OK } (bound 0.0.0.0:8000, warmup ${elapsed}s, peak VRAM ${OFFLINE_PEAK_VRAM} MiB)"
          passed_offline=true
          break
          ;;
        BAD200*)
          offline_result="FAIL: HTTP 200 with invalid keepalive body: ${probe#BAD200 }"
          break
          ;;
        HTTP*)
          offline_result="FAIL: server answered ${probe}"
          break
          ;;
        COLD*|SILENT)
          ;;
      esac
    fi

    sleep 3
  done

  echo "  Result: $offline_result"

  # Check logs for DNS/offline violations (ignore harmless albumentations check_version UserWarning per official docs)
  dns_hits=$(docker logs "$CID_OFFLINE" 2>&1 \
    | grep -v "albumentations/check_version.py" \
    | grep -Ei "NameResolutionError|Temporary failure in name resolution|OfflineModeIsEnabled|dns error" || true)
  if [ -n "$dns_hits" ]; then
    echo "  FAIL: Detected DNS/offline errors in container logs:" >&2
    echo "$dns_hits" | head -n 10 >&2
    passed_offline=false
  fi

  if [ "$passed_offline" != "true" ]; then
    echo "--- Last 40 lines of offline container log ---" >&2
    docker logs --tail 40 "$CID_OFFLINE" 2>&1 >&2 || true
    exit 1
  fi

  docker rm -f "$CID_OFFLINE" >/dev/null 2>&1 || true
  CID_OFFLINE=""
  sleep 2
fi

# ------------------------------------------------------------------------------
# Stage 2: 12x Concurrent Mock Inference Benchmark against container port 8000
# ------------------------------------------------------------------------------
EFFECTIVE_PORT=$(resolve_host_port "$HOST_PORT")
echo ""
if [ "$EFFECTIVE_PORT" != "$HOST_PORT" ]; then
  echo "  Note: host port ${HOST_PORT} is already in use; mapping 127.0.0.1:${EFFECTIVE_PORT} -> container:8000"
fi
echo "[Stage 2/2] Starting server on localhost:${EFFECTIVE_PORT} -> container:8000 (--dns 127.0.0.1) for ${CONCURRENCY}x concurrency benchmark..."

CID_BENCH=$(docker run -d \
  -p "127.0.0.1:${EFFECTIVE_PORT}:8000" \
  --dns 127.0.0.1 \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --gpus device=0 \
  -e "AUTH_TOKEN=${AUTH_TOKEN_VALUE}" \
  -e "TORCH_LOGS=recompiles" \
  "${DOCKER_ENV_FLAGS[@]}" \
  "$IMAGE" "${EXTRA_ARGS[@]}")

start_ts=$SECONDS
ready=false
BENCH_WARMUP_VRAM=0

while :; do
  vram=$(query_vram_mib || true)
  if [ -n "$vram" ]; then
    [ "$vram" -gt "$BENCH_WARMUP_VRAM" ] && BENCH_WARMUP_VRAM="$vram"
    check_vram_ceiling "$vram" "Stage 2 warmup" || {
      docker logs --tail 30 "$CID_BENCH" 2>&1 || true
      exit 1
    }
  fi

  running=$(docker inspect -f '{{.State.Running}}' "$CID_BENCH" 2>/dev/null || echo "false")
  if [ "$running" != "true" ]; then
    echo "FAIL: benchmark container exited during warmup." >&2
    docker logs --tail 40 "$CID_BENCH" 2>&1 >&2 || true
    exit 1
  fi

  elapsed=$((SECONDS - start_ts))
  if [ "$elapsed" -ge "$WARMUP_TIMEOUT_S" ]; then
    echo "FAIL: server did not answer keepalive on localhost:8000 within ${WARMUP_TIMEOUT_S}s." >&2
    docker logs --tail 40 "$CID_BENCH" 2>&1 >&2 || true
    exit 1
  fi

  body=$(curl -sS --noproxy '*' -m 5 -X POST \
    -H "Authorization: Bearer ${AUTH_TOKEN_VALUE}" \
    -w "\n%{http_code}" \
    "http://127.0.0.1:${EFFECTIVE_PORT}/api/v1/keepalive" 2>/dev/null || true)
  code=$(echo "$body" | tail -n1)
  payload=$(echo "$body" | sed '$d')

  if [ "$code" = "200" ] && validate_keepalive_json "$payload"; then
    echo "  Server ready on localhost:${EFFECTIVE_PORT} (-> container:8000) in ${elapsed}s: $payload (warmup peak VRAM: ${BENCH_WARMUP_VRAM} MiB)"
    ready=true
    break
  elif [ -n "$code" ] && [ "$code" != "000" ] && [ "$code" != "429" ] && [ "$code" -lt 500 ] 2>/dev/null; then
    echo "FAIL: keepalive returned HTTP ${code}: ${payload}" >&2
    docker logs --tail 30 "$CID_BENCH" 2>&1 >&2 || true
    exit 1
  fi

  sleep 3
done

[ "$ready" = "true" ] || exit 1

READY_LOG_LINES=$(docker logs "$CID_BENCH" 2>&1 | wc -l | tr -d '[:space:]')

BENCH_ARGS=(
  --host localhost
  --port "$EFFECTIVE_PORT"
  --token "$AUTH_TOKEN_VALUE"
  --concurrency "$CONCURRENCY"
  --rounds "$ROUNDS"
  --max-vram-mib "$MAX_VRAM_MIB"
  --max-latency-s "$MAX_LATENCY_S"
)
if [ -n "$JSON_OUT" ]; then
  BENCH_ARGS+=(--json-out "$JSON_OUT")
fi

set +e
"$POSITRONIC_PY" "$SCRIPT_DIR/bench_concurrency.py" "${BENCH_ARGS[@]}"
BENCH_EC=$?
set -e

# Always dump post-warmup container logs for diagnostics & recompile inspection
POST_READY_LOGS=$(docker logs "$CID_BENCH" 2>&1 | tail -n +"$((READY_LOG_LINES + 1))" || true)
if [ "$BENCH_EC" -ne 0 ]; then
  echo "--- Post-warmup container logs (last 60 lines) ---" >&2
  printf '%s\n' "$POST_READY_LOGS" | tail -n 60 >&2
  exit "$BENCH_EC"
fi

# Check post-warmup container logs for any torch.compile recompiles during concurrent serving
RECOMPILE_HITS=$(printf '%s\n' "$POST_READY_LOGS" \
  | grep -Ei "Recompiling function|torch\._dynamo\.recompiles|recompile_limit|guard failure" || true)
if [ -n "$RECOMPILE_HITS" ]; then
  echo "" >&2
  echo "FAIL: Detected torch.compile recompiles after warmup during 12x concurrent run:" >&2
  echo "$RECOMPILE_HITS" | head -n 20 >&2
  exit 1
fi

echo "Recompile check: PASS (0 post-warmup torch.compile recompiles detected)"
echo ""
echo "ALL LOCAL PRE-FLIGHT CHECKS PASSED."
