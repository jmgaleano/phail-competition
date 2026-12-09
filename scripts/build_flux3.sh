#!/usr/bin/env bash
# Build custom FLUX 3 Action DROID FP8r policy image using BuildKit secret mount.
# Usage:
#   bash scripts/build_flux3.sh [subfolder] [tag]
# Defaults:
#   subfolder = variants/sd-fp8r
#   tag       = phail/flux3-action:sd-fp8r

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

SUBFOLDER="${1:-variants/sd-fp8r}"
DEFAULT_TAG="phail/flux3-action:${SUBFOLDER#variants/}"
TAG="${2:-$DEFAULT_TAG}"
TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.hf_token}"
POSITRONIC_REPO="${POSITRONIC_REPO:-https://github.com/Positronic-Robotics/positronic.git}"
POSITRONIC_REV="${POSITRONIC_REV:-05afff75ff0abf2d0d7ee5769db05f61b7279e6a}"

if [ ! -s "$TOKEN_FILE" ]; then
  echo "ERROR: HF token file missing or empty: $TOKEN_FILE" >&2
  exit 1
fi

cd "$REPO_ROOT"
if [ ! -f "reference/positronic/pyproject.toml" ]; then
  echo "=== Cloning Positronic-Robotics/positronic @ ${POSITRONIC_REV} into reference/positronic/ ==="
  mkdir -p reference
  rm -rf reference/positronic
  git clone --filter=blob:none --no-checkout "$POSITRONIC_REPO" reference/positronic
  git -C reference/positronic fetch --depth 1 origin "$POSITRONIC_REV"
  git -C reference/positronic checkout "$POSITRONIC_REV"
fi
echo "=== Building $TAG (subfolder=$SUBFOLDER) ==="
docker buildx build \
  --platform linux/amd64 \
  --secret "id=hf_token,src=${TOKEN_FILE}" \
  --provenance=false \
  --sbom=false \
  --build-arg "FLUX_POLICY_SUBFOLDER=${SUBFOLDER}" \
  -f policies/flux3-action/Dockerfile \
  -t "$TAG" \
  --load \
  .
