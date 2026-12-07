#!/usr/bin/env bash
# Measure Docker image size and file count against Positronic competition limits:
#   - Compressed image <= 50 GB (50,000,000,000 bytes)
#   - Unpacked image   <= 55 GB (55,000,000,000 bytes, 4,096-byte block-rounded)
#   - File count       <= 3,300,000 files
#
# Uses in-container xdev walk (works reliably on Docker Desktop containerd image stores
# where `docker inspect .Size` sums both compressed blobs and unpacked snapshots) plus
# streaming `docker save | gzip -1` as a conservative compressed-size measurement.
#
# Usage:
#   bash scripts/check_image_limits.sh <image> [json_out]

set -euo pipefail

IMAGE="${1:?usage: $0 <image> [json_out]}"
JSON_OUT="${2:-}"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "ERROR: Image '$IMAGE' not found locally." >&2
  exit 1
fi

DOCKER_SIZE_BYTES=$(docker image inspect -f '{{.Size}}' "$IMAGE")
echo "=== Image Limit Check: $IMAGE ==="
echo "docker inspect .Size: $(python3 -c "print(f'{$DOCKER_SIZE_BYTES / 1e9:.2f} GB (note: Docker Desktop containerd sums blobs+unpacked)')")"

UNPACKED_JSON=$(docker run --rm -i --network=none --entrypoint python3 "$IMAGE" - <<'PY'
import json, os, stat

BLOCK = 4096
root_dev = os.lstat("/").st_dev
file_count = 0
raw_bytes = 0
block_bytes = 0

stack = ["/"]
while stack:
    d = stack.pop()
    try:
        entries = os.scandir(d)
    except OSError:
        continue
    with entries:
        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if st.st_dev != root_dev:
                continue
            file_count += 1
            if stat.S_ISREG(st.st_mode):
                sz = st.st_size
                raw_bytes += sz
                block_bytes += ((sz + BLOCK - 1) // BLOCK) * BLOCK if sz > 0 else 0
            else:
                block_bytes += BLOCK
                if stat.S_ISDIR(st.st_mode):
                    stack.append(entry.path)

print(json.dumps({
    "file_count": file_count,
    "raw_unpacked_bytes": raw_bytes,
    "block_4k_unpacked_bytes": block_bytes,
}))
PY
)

echo "Measuring compressed archive size via docker save | gzip -1 (CPU-only, ~1-3 min)..."
COMPRESSED_BYTES=$(docker save "$IMAGE" | gzip -1 -c | wc -c | tr -d '[:space:]')

python3 - "$IMAGE" "$DOCKER_SIZE_BYTES" "$UNPACKED_JSON" "$COMPRESSED_BYTES" "$JSON_OUT" <<'PY'
import json, sys

image, docker_b, unpacked_raw, comp_b, json_out = (
    sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
)

LIMIT_COMP = 50_000_000_000
LIMIT_UNPACK = 55_000_000_000
LIMIT_FILES = 3_300_000

raw_b = unpacked_raw["raw_unpacked_bytes"]
unpacked_4k = unpacked_raw["block_4k_unpacked_bytes"]
files = unpacked_raw["file_count"]
comp_ok = comp_b <= LIMIT_COMP
unpacked_ok = unpacked_4k <= LIMIT_UNPACK
files_ok = files <= LIMIT_FILES
passed = comp_ok and unpacked_ok and files_ok

report = {
    "image": image,
    "passed": passed,
    "docker_inspect_size_bytes": docker_b,
    "raw_unpacked_bytes": raw_b,
    "raw_unpacked_gb": round(raw_b / 1e9, 3),
    "block_4k_unpacked_bytes": unpacked_4k,
    "block_4k_unpacked_gb": round(unpacked_4k / 1e9, 3),
    "unpacked_limit_gb": 55.0,
    "unpacked_ok": unpacked_ok,
    "compressed_gzip1_bytes": comp_b,
    "compressed_gzip1_gb": round(comp_b / 1e9, 3),
    "compressed_limit_gb": 50.0,
    "compressed_ok": comp_ok,
    "file_count": files,
    "file_limit": LIMIT_FILES,
    "files_ok": files_ok,
}

print(f"Unpacked (raw):       {report['raw_unpacked_gb']:.2f} GB")
print(f"Unpacked (4K blocks): {report['block_4k_unpacked_gb']:.2f} GB / 55.00 GB ({'PASS' if unpacked_ok else 'FAIL'})")
print(f"Compressed (gzip -1): {report['compressed_gzip1_gb']:.2f} GB / 50.00 GB ({'PASS' if comp_ok else 'FAIL'})")
print(f"File count:           {files:,} / {LIMIT_FILES:,} ({'PASS' if files_ok else 'FAIL'})")
print(f"Overall image gate:   {'PASS' if passed else 'FAIL'}")

if json_out:
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

sys.exit(0 if passed else 1)
PY
