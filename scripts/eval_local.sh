#!/usr/bin/env bash
# Run a local MolmoSpaces practice eval against a Docker policy image (ZERO cloud quota used).
#
# Usage:
#   bash scripts/eval_local.sh <image> [eval_name] [output_subdir]
#
# Defaults:
#   eval_name     = molmo.franka_pick_mini      (20 public episodes; or molmo.franka_pick_mini_strict)
#   output_subdir = baseline                    (writes under evals/<output_subdir>/)
#
# Environment overrides:
#   MLSPACES_ASSETS_DIR=$HOME/molmospaces/assets
#   MLSPACES_CACHE_DIR=$HOME/molmospaces/cache
#   WARMUP_TIMEOUT_S=600
#   HOST_PORT=8000

set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

IMAGE="${1:?usage: $0 <image> [eval_name] [output_subdir] [extra container args...]}"
EVAL_NAME="${2:-molmo.franka_pick_mini}"
OUT_SUBDIR="${3:-baseline}"
shift 3 2>/dev/null || shift "$#"
EXTRA_ARGS=("$@")
EXTRA_ENV_STR="${EXTRA_ENV:-}"
DOCKER_ENV_FLAGS=()
if [ -n "$EXTRA_ENV_STR" ]; then
  read -r -a _env_items <<< "$EXTRA_ENV_STR"
  for _kv in "${_env_items[@]}"; do
    DOCKER_ENV_FLAGS+=(-e "$_kv")
  done
fi
OUT_DIR="${REPO_ROOT}/evals/${OUT_SUBDIR}"
EPISODES_DIR="${OUT_DIR}/episodes"

export MLSPACES_ASSETS_DIR="${MLSPACES_ASSETS_DIR:-$HOME/molmospaces/assets}"
export MLSPACES_CACHE_DIR="${MLSPACES_CACHE_DIR:-$HOME/molmospaces/cache}"
WARMUP_TIMEOUT_S="${WARMUP_TIMEOUT_S:-600}"
HOST_PORT="${HOST_PORT:-8000}"
POSITRONIC_BIN="${HOME}/.local/bin/positronic"
POSITRONIC_PY="${HOME}/.local/share/uv/tools/positronic/bin/python"

mkdir -p "$MLSPACES_ASSETS_DIR" "$MLSPACES_CACHE_DIR" "$OUT_DIR" "$EPISODES_DIR"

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

EFFECTIVE_PORT=$(resolve_host_port "$HOST_PORT")

CID=""
cleanup() {
  [ -n "$CID" ] && docker rm -f "$CID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "================================================================"
echo "Local MolmoSpaces Practice Eval (ZERO cloud quota)"
echo "Image:        $IMAGE"
echo "Eval:         $EVAL_NAME"
echo "Output dir:   $OUT_DIR"
echo "Episodes dir: $EPISODES_DIR"
echo "Assets dir:   $MLSPACES_ASSETS_DIR"
echo "Endpoint:     localhost:${EFFECTIVE_PORT} -> container:8000"
echo "================================================================"

# Start policy container on container:8000 with GPU 0 and DNS blocked
CID=$(docker run -d \
  -p "127.0.0.1:${EFFECTIVE_PORT}:8000" \
  --dns 127.0.0.1 \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --gpus device=0 \
  "${DOCKER_ENV_FLAGS[@]}" \
  "$IMAGE" "${EXTRA_ARGS[@]}")

start_ts=$SECONDS
ready=false
while :; do
  if [ "$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null || echo false)" != "true" ]; then
    echo "FAIL: policy container exited during startup." >&2
    docker logs --tail 40 "$CID" 2>&1 >&2 || true
    exit 1
  fi
  if [ $((SECONDS - start_ts)) -ge "$WARMUP_TIMEOUT_S" ]; then
    echo "FAIL: policy server did not answer keepalive within ${WARMUP_TIMEOUT_S}s." >&2
    docker logs --tail 40 "$CID" 2>&1 >&2 || true
    exit 1
  fi
  code=$(curl -sS --noproxy '*' -o /dev/null -w '%{http_code}' -m 5 -X POST "http://127.0.0.1:${EFFECTIVE_PORT}/api/v1/keepalive" 2>/dev/null || true)
  if [ "$code" = "200" ]; then
    echo "Policy server ready in $((SECONDS - start_ts))s."
    ready=true
    break
  fi
  sleep 3
done
[ "$ready" = "true" ] || exit 1

LOG_FILE="${OUT_DIR}/eval_run.log"
echo "Running local eval: $EVAL_NAME (logging to $LOG_FILE)..."

# Run local eval (uses --policy=.remote -> strictly local, never submits to cloud)
set +e
"$POSITRONIC_BIN" eval run \
  --eval="$EVAL_NAME" \
  --policy=.remote \
  --policy.address.host=localhost \
  --policy.address.port="$EFFECTIVE_PORT" \
  --output_dir="$EPISODES_DIR" \
  2>&1 | tee "$LOG_FILE"
EVAL_EC=${PIPESTATUS[0]}
set -e

docker logs --tail 200 "$CID" > "${OUT_DIR}/policy_container.log" 2>&1 || true

# Write structured summary JSON including per-episode details
"$POSITRONIC_PY" - "$IMAGE" "$EVAL_NAME" "$OUT_DIR" "$EPISODES_DIR" "$LOG_FILE" "$EVAL_EC" <<'PY'
import json, pathlib, re, sys
from positronic.dataset.episode import META_PATH
from positronic.dataset.local_dataset import LocalDataset
from positronic_evals.evals import EvalRef, public_eval
from positronic_evals.labels import label
from positronic_evals.scoring import score

image, eval_name, out_dir, ep_dir, log_file, ec = (
    sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
)
text = pathlib.Path(log_file).read_text(encoding="utf-8", errors="replace")
m = re.findall(r"score\s+([0-9.]+)\s+over\s+(\d+)\s+episodes,\s+(\d+)\s+unscored", text)

episodes_detail = []
scored_summary = None
try:
    definition = public_eval(EvalRef(eval_name))
    ds = LocalDataset(pathlib.Path(ep_dir))
    labels_list = []
    for ep in ds:
        ep_path = pathlib.Path(ep.meta[META_PATH])
        given = label(ep_path, definition.scoring.labelers)
        val = None if given is None else given[1]
        labels_list.append(val)
        dur_s = None
        try:
            tl = next(iter(ep.timelines))
            b = ep.bounds(tl)
            dur_s = round((b.finish - b.start) / 1e9, 2)
        except Exception:
            pass
        outcome = None
        sec_to_end = None
        if val is not None:
            events = getattr(val, "events", ()) or ()
            if events:
                outcome = getattr(events[-1], "kind", str(events[-1]))
            else:
                outcome = getattr(val, "name", None) or str(val)
            sec_to_end = getattr(val, "seconds_to_end", None)
        episodes_detail.append({
            "episode_dir": ep_path.name,
            "episode_index": ep.static.get("molmo.episode_index"),
            "task": ep.static.get("task"),
            "exterior_sides": ep.static.get("molmo.exterior_sides"),
            "success_profile": ep.static.get("molmo.success_profile"),
            "duration_s": dur_s,
            "seconds_to_end": sec_to_end,
            "labeler": None if given is None else str(given[0]),
            "outcome": outcome,
        })
    if labels_list:
        sc = score(definition.scoring, labels_list)
        scored_summary = {"primary": sc.primary, "episodes": sc.episodes, "unscored": sc.unscored}
except Exception as exc:
    episodes_detail = [{"parse_error": repr(exc)}]

passed_ep = sum(1 for e in episodes_detail if str(e.get("outcome", "")).lower() == "success")
summary = {
    "image": image,
    "eval": eval_name,
    "exit_code": ec,
    "score": float(m[-1][0]) if m else (scored_summary["primary"] if scored_summary else None),
    "episodes": int(m[-1][1]) if m else (scored_summary["episodes"] if scored_summary else None),
    "unscored": int(m[-1][2]) if m else (scored_summary["unscored"] if scored_summary else None),
    "passed_episodes": passed_ep,
    "failed_episodes": len(episodes_detail) - passed_ep,
    "output_dir": out_dir,
    "episodes_dir": ep_dir,
    "episode_results": episodes_detail,
}
(pathlib.Path(out_dir) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("=== Local Eval Summary ===")
print(json.dumps({k: v for k, v in summary.items() if k != "episode_results"}, indent=2))
PY

exit "$EVAL_EC"
