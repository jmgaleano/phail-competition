# syntax=docker/dockerfile:1.7
# Custom PhAIL Competition policy image: FLUX 3 Action DROID (prequantized FP8r)
# Derived from Positronic's reference/positronic/docker/Dockerfile.serve-flux3-action,
# adapted to fit strictly under the 24,192 MiB 1g.24gb MIG VRAM ceiling with zero
# runtime torch.compile recompiles and configurable text-encoder placement.
#
# Build from repository root (c:\dev\PhAIL\phail-competition):
#   docker buildx build --platform linux/amd64 \
#     --secret id=hf_token,src=$HOME/.hf_token \
#     --provenance=false --sbom=false \
#     --build-arg FLUX_POLICY_SUBFOLDER=variants/sd-fp8r \
#     -f policies/flux3-action/Dockerfile \
#     -t phail/flux3-action:sd-fp8r --load .
#
# IMPORTANT: HF_TOKEN is passed exclusively via BuildKit secret mount and NEVER
# enters any image layer or ENV variable.

ARG FLUX_POLICY_REPO=black-forest-labs/flux-3-action-droid
ARG FLUX_POLICY_REVISION=3d0887bdc7acee1686b19afac267125d519ff4f1
ARG FLUX_POLICY_SUBFOLDER=variants/sd-fp8r
ARG FLUX_BASE_REPO=black-forest-labs/flux-3-action-base
ARG FLUX_BASE_REVISION=62878e2925e59b7a89ec14463ce89932624c490d
ARG HF_TOKEN_SECRET=hf_token
ARG FLUX_ACTION_REV=aea7863fbbbda1e282fa7bde2054e290bf09b3f8

# Pinned hub stage matching BFL's lock so offline cache writes trees/ listings.
# Each weight stage downloads into a persistent BuildKit cache mount first (resumable
# across transient network errors) and exports only the requested snapshot files.
FROM python:3.12-slim@sha256:05cda9777409a9c3ffddd94a4c476b79f0769a0b4857f0c7ed9226b6800b0d6f AS hub
ENV HF_HOME=/opt/hf-home \
    HF_HUB_ENABLE_HF_TRANSFER=0
RUN pip install --no-cache-dir huggingface_hub==1.30.0

FROM hub AS dit
ARG FLUX_POLICY_REPO FLUX_POLICY_REVISION FLUX_POLICY_SUBFOLDER HF_TOKEN_SECRET
RUN --mount=type=secret,id=$HF_TOKEN_SECRET \
    --mount=type=cache,id=phail-hf-dit,target=/tmp/hf-cache \
    export HF_TOKEN="$(cat /run/secrets/$HF_TOKEN_SECRET)" \
 && STAGE_HF="/tmp/hf-cache/$(echo "$FLUX_POLICY_SUBFOLDER" | tr '/' '_')" \
 && mkdir -p "$STAGE_HF" /opt/hf-home/hub \
 && HF_HOME="$STAGE_HF" python -c "from huggingface_hub import snapshot_download as d; d('$FLUX_POLICY_REPO', revision='$FLUX_POLICY_REVISION', allow_patterns=['$FLUX_POLICY_SUBFOLDER/*.safetensors'])" \
 && cp -a "$STAGE_HF/hub/." /opt/hf-home/hub/

FROM hub AS video-vae
ARG FLUX_BASE_REPO FLUX_BASE_REVISION HF_TOKEN_SECRET
RUN --mount=type=secret,id=$HF_TOKEN_SECRET \
    --mount=type=cache,id=phail-hf-vae,target=/tmp/hf-cache \
    export HF_TOKEN="$(cat /run/secrets/$HF_TOKEN_SECRET)" \
 && HF_HOME=/tmp/hf-cache python -c "from huggingface_hub import snapshot_download as d; d('$FLUX_BASE_REPO', revision='$FLUX_BASE_REVISION', allow_patterns=['video_vae.safetensors'])" \
 && mkdir -p /opt/hf-home/hub \
 && cp -a /tmp/hf-cache/hub/. /opt/hf-home/hub/

FROM hub AS text-encoder-1
ARG FLUX_BASE_REPO FLUX_BASE_REVISION HF_TOKEN_SECRET
RUN --mount=type=secret,id=$HF_TOKEN_SECRET \
    --mount=type=cache,id=phail-hf-te1,target=/tmp/hf-cache \
    export HF_TOKEN="$(cat /run/secrets/$HF_TOKEN_SECRET)" \
 && HF_HOME=/tmp/hf-cache python -c "from huggingface_hub import snapshot_download as d; d('$FLUX_BASE_REPO', revision='$FLUX_BASE_REVISION', allow_patterns=['text_encoder/model-00001-of-00002.safetensors'])" \
 && mkdir -p /opt/hf-home/hub \
 && cp -a /tmp/hf-cache/hub/. /opt/hf-home/hub/

FROM hub AS text-encoder-2
ARG FLUX_BASE_REPO FLUX_BASE_REVISION HF_TOKEN_SECRET
RUN --mount=type=secret,id=$HF_TOKEN_SECRET \
    --mount=type=cache,id=phail-hf-te2,target=/tmp/hf-cache \
    export HF_TOKEN="$(cat /run/secrets/$HF_TOKEN_SECRET)" \
 && HF_HOME=/tmp/hf-cache python -c "from huggingface_hub import snapshot_download as d; d('$FLUX_BASE_REPO', revision='$FLUX_BASE_REVISION', allow_patterns=['text_encoder/model-00002-of-00002.safetensors'])" \
 && mkdir -p /opt/hf-home/hub \
 && cp -a /tmp/hf-cache/hub/. /opt/hf-home/hub/

FROM hub AS small-files
ARG FLUX_POLICY_REPO FLUX_POLICY_REVISION FLUX_POLICY_SUBFOLDER FLUX_BASE_REPO FLUX_BASE_REVISION HF_TOKEN_SECRET
RUN --mount=type=secret,id=$HF_TOKEN_SECRET \
    --mount=type=cache,id=phail-hf-small,target=/tmp/hf-cache \
    export HF_TOKEN="$(cat /run/secrets/$HF_TOKEN_SECRET)" \
 && STAGE_HF="/tmp/hf-cache/$(echo "$FLUX_POLICY_SUBFOLDER" | tr '/' '_')" \
 && mkdir -p "$STAGE_HF" /opt/hf-home/hub /opt/flux3_action \
 && HF_HOME="$STAGE_HF" python -c "from huggingface_hub import snapshot_download as d; d('$FLUX_POLICY_REPO', revision='$FLUX_POLICY_REVISION', allow_patterns=['$FLUX_POLICY_SUBFOLDER/*.json', '$FLUX_POLICY_SUBFOLDER/README.md', 'LICENSE.md'])" \
 && HF_HOME="$STAGE_HF" python -c "from huggingface_hub import snapshot_download as d; d('$FLUX_BASE_REPO', revision='$FLUX_BASE_REVISION', allow_patterns=['text_encoder/*.json', 'text_encoder/*.txt', 'text_encoder/README.md'])" \
 && cp -a "$STAGE_HF/hub/." /opt/hf-home/hub/ \
 && cp -L "/opt/hf-home/hub/models--$(echo "$FLUX_POLICY_REPO" | sed 's|/|--|g')/snapshots/$FLUX_POLICY_REVISION/LICENSE.md" \
      /opt/flux3_action/LICENSE.md

FROM python:3.12-slim-bookworm AS runtime-base
ARG FLUX_ACTION_REV

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential ca-certificates git libturbojpeg0 \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11.31 /uv /usr/local/bin/uv

# BFL's flux-action runtime (Apache-2.0, lock pins torch 2.10.0+cu128 for Blackwell sm_120).
WORKDIR /opt/flux-action
RUN git clone https://github.com/black-forest-labs/flux-action.git . \
 && git checkout "$FLUX_ACTION_REV" \
 && uv sync --locked --no-dev --python 3.12 --extra encoders
RUN uv pip install --python .venv/bin/python 'natten==0.21.6+torch2100cu128' -f https://whl.natten.org/

ARG FLUX_POLICY_REPO FLUX_POLICY_REVISION FLUX_POLICY_SUBFOLDER
ENV HF_HOME=/opt/hf-home \
    FLUX_POLICY_REPO=${FLUX_POLICY_REPO} \
    FLUX_POLICY_REVISION=${FLUX_POLICY_REVISION} \
    FLUX_POLICY_SUBFOLDER=${FLUX_POLICY_SUBFOLDER} \
    FLUX_TEXT_ENCODER_MODE=gpu \
    FLUX_TEXT_FIXED_LENGTH=80 \
    FLUX_WARMUP_CALLS=3 \
    FLUX_EARLY_SPLICE=1 \
    FLUX_EARLY_SPLICE_MAX_SEC=0.65 \
    FLUX_AUTO_CAMERA_ORDER=1 \
    FLUX_SPLICE_SMOOTHER=1 \
    FLUX_SPLICE_BLEND_STEPS=5 \
    FLUX_LOG_EVERY_CALLS=50 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/positronic-vendors \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=600

# Install Positronic thin model_server and wire packages from our local reference clone.
COPY reference/positronic/pyproject.toml reference/positronic/uv.lock /opt/positronic-packages/
COPY reference/positronic/client/pyproject.toml /opt/positronic-packages/client/
COPY reference/positronic/wire/pyproject.toml /opt/positronic-packages/wire/
COPY reference/positronic/model_server/pyproject.toml /opt/positronic-packages/model_server/
COPY reference/positronic/vocabulary/pyproject.toml /opt/positronic-packages/vocabulary/
COPY reference/positronic/evals/pyproject.toml /opt/positronic-packages/evals/
COPY reference/positronic/docker/install-model-server-deps.sh /opt/positronic-packages/install-model-server-deps.sh
RUN --mount=type=cache,target=/root/.cache/uv \
    sed -i 's/\r$//' /opt/positronic-packages/install-model-server-deps.sh \
 && bash /opt/positronic-packages/install-model-server-deps.sh /opt/flux-action/.venv/bin/python
COPY --link reference/positronic/wire /opt/positronic-packages/wire
COPY --link reference/positronic/model_server /opt/positronic-packages/model_server
RUN uv pip install --python /opt/flux-action/.venv/bin/python --no-deps \
      /opt/positronic-packages/wire /opt/positronic-packages/model_server \
 && uv pip check --python /opt/flux-action/.venv/bin/python

WORKDIR /opt/positronic-vendors
COPY --link policies/flux3-action/serving /opt/positronic-vendors/flux3_serving

FROM runtime-base AS final
# Copy weights in independent layers so adapter edits never re-copy or re-push weights.
COPY --link --from=dit /opt/hf-home/hub /opt/hf-home/hub
COPY --link --from=video-vae /opt/hf-home/hub /opt/hf-home/hub
COPY --link --from=text-encoder-1 /opt/hf-home/hub /opt/hf-home/hub
COPY --link --from=text-encoder-2 /opt/hf-home/hub /opt/hf-home/hub
COPY --link --from=small-files /opt/hf-home/hub /opt/hf-home/hub

# FLUX Kommunity License v1.0 §3.a-3.b compliance artifacts.
COPY --link --from=small-files /opt/flux3_action/LICENSE.md /opt/flux3_action/
COPY --link policies/flux3-action/NOTICE /opt/flux3_action/

# Strict offline enforcement at runtime.
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    UV_OFFLINE=1 \
    UV_NO_SYNC=1

EXPOSE 8000
STOPSIGNAL SIGINT
ENTRYPOINT ["/opt/flux-action/.venv/bin/python", "-m", "flux3_serving.server"]
CMD ["droid_3cam"]

LABEL org.opencontainers.image.title="phail-flux3-action-fp8r" \
    org.opencontainers.image.description="FLUX 3 Action DROID FP8r with 24GB-safe text-encoder handling and fixed-length prompt warmup, served over Positronic session protocol v3. FLUX Kommunity License v1.0: see /opt/flux3_action/NOTICE and /opt/flux3_action/LICENSE.md." \
    org.opencontainers.image.licenses="LicenseRef-FLUX-Kommunity-1.0 AND Apache-2.0"
