#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: bash build_server.sh <tag>"
  exit 1
fi

TAG="$1"
REGISTRY="${REGISTRY:-cw-aiharbor-aws.pzvtudj.com}"
PROJECT="${HARBOR_PROJECT:-classify_ocr}"
IMAGE_NAME="${SERVER_IMAGE_NAME:-faiss-vector-server}"
LOCAL_IMAGE="${IMAGE_NAME}:${TAG}"
REMOTE_IMAGE="${REGISTRY}/${PROJECT}/${IMAGE_NAME}:${TAG}"

# git checkout master
# git pull
git tag -a "${TAG}" -m "${TAG}" || true
git push origin "${TAG}" || true
# git push origin master

# # Không hardcode password trong repo. Truyền qua env:
# # export HARBOR_USER='cw-ai-prod'
# # export HARBOR_PASSWORD='your-password'
# if [ -n "${HARBOR_USER:-}" ] && [ -n "${HARBOR_PASSWORD:-}" ]; then
#   echo "${HARBOR_PASSWORD}" | docker login "https://${REGISTRY}" -u "${HARBOR_USER}" --password-stdin
# else
#   echo "Skip docker login: HARBOR_USER/HARBOR_PASSWORD not set"
# fi

docker build -f Dockerfile.server -t "${LOCAL_IMAGE}" .
docker tag "${LOCAL_IMAGE}" "${REMOTE_IMAGE}"
docker push "${REMOTE_IMAGE}"

echo "Pushed SERVER image: ${REMOTE_IMAGE}"
