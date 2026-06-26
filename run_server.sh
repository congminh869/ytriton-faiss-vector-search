#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${SERVER_IMAGE_NAME:-faiss-vector-server-local}"
NETWORK_NAME="${NETWORK_NAME:-faiss-network}"
CONTAINER_NAME="${SERVER_CONTAINER_NAME:-faiss-vector-server}"

docker network create "${NETWORK_NAME}" >/dev/null 2>&1 || true

docker build -f Dockerfile.server -t "${IMAGE_NAME}" .

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run --rm --gpus all \
  --name "${CONTAINER_NAME}" \
  -e CONFIG_PATH=/workspace/app/config/config.yaml \
  -e FAISS_USE_GPU="${FAISS_USE_GPU:-true}" \
  -e FAISS_GPU_ID="${FAISS_GPU_ID:-0}" \
  -e EMBEDDING_MODEL_NAME="${EMBEDDING_MODEL_NAME:-sentence-transformers/all-MiniLM-L6-v2}" \
  -e TRITON_GRPC_PORT="${TRITON_GRPC_PORT:-8001}" \
  -e TRITON_HTTP_PORT="${TRITON_HTTP_PORT:-8000}" \
  -e TRITON_METRICS_PORT="${TRITON_METRICS_PORT:-8002}" \
  --network "${NETWORK_NAME}" \
  -p 8001:8001 \
  -p 8008:8000 \
  -p 8002:8002 \
  -v "$(pwd):/workspace" \
  --shm-size 2g \
  --tty \
  "${IMAGE_NAME}" \
  python -m app.server.TritonServer
