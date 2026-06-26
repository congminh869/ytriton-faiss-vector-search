#!/usr/bin/env bash
set -euo pipefail

IMAGE_NAME="${API_IMAGE_NAME:-faiss-vector-api-local}"
NETWORK_NAME="${NETWORK_NAME:-faiss-network}"
CONTAINER_NAME="${API_CONTAINER_NAME:-faiss-vector-api}"
TRITON_HOST_VALUE="${TRITON_HOST:-faiss-vector-server}"

docker network create "${NETWORK_NAME}" >/dev/null 2>&1 || true

docker build -f Dockerfile.api -t "${IMAGE_NAME}" .

docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker run --rm \
  --name "${CONTAINER_NAME}" \
  -e CONFIG_PATH=/workspace/app/config/config.yaml \
  -e TRITON_HOST="${TRITON_HOST_VALUE}" \
  -e TRITON_GRPC_PORT="${TRITON_GRPC_PORT:-8001}" \
  -e TRITON_HTTP_PORT="${TRITON_HTTP_PORT:-8000}" \
  -e DEFAULT_FEATURE_NAME="${DEFAULT_FEATURE_NAME:-data1}" \
  -e GPU_CALL_CONCURRENCY="${GPU_CALL_CONCURRENCY:-4}" \
  -e INFERENCE_TIMEOUT_S="${INFERENCE_TIMEOUT_S:-30}" \
  -e INIT_TIMEOUT_S="${INIT_TIMEOUT_S:-60}" \
  --network "${NETWORK_NAME}" \
  -p 8000:8080 \
  -v "$(pwd):/workspace" \
  --shm-size 1g \
  --tty \
  "${IMAGE_NAME}" \
  uvicorn app.api.main:app --host 0.0.0.0 --port 8080 --workers "${FASTAPI_WORKERS:-1}"
