#!/usr/bin/env bash
# Build and optionally push the container image.
# Usage: ./docs/dev/docker/build-image.sh [TAG]
#   TAG defaults to "latest"
#   PUSH=1 ./docs/dev/docker/build-image.sh 1.0.0   # build + push
set -euo pipefail

REGISTRY="registry.compute.isst.fraunhofer.de/container.im/test"
IMAGE_NAME="${IMAGE_NAME:-myapp}"
TAG="${1:-latest}"
FULL_IMAGE="${REGISTRY}/${IMAGE_NAME}:${TAG}"

# Always build from the repository root, regardless of where we are called from
cd "$(dirname "$0")/../../.."

echo ">>> Building ${FULL_IMAGE}"
docker build -t "${FULL_IMAGE}" .

# Push only when explicitly requested (PUSH=1)
if [[ "${PUSH:-0}" == "1" ]]; then
  echo ">>> Logging in to ${REGISTRY%%/*}"
  docker login "${REGISTRY%%/*}"
  echo ">>> Pushing ${FULL_IMAGE}"
  docker push "${FULL_IMAGE}"
fi

echo ">>> Done: ${FULL_IMAGE}"
