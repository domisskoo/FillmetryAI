#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${API_KEY:?Export API_KEY from your secret manager}"
export MODEL_STORE="${MODEL_STORE:-$PWD/models/registry}"
mkdir -p "$MODEL_STORE"
case "${1:-deploy}" in
  deploy) docker compose build ;;
  rollback) python -m training.registry "$MODEL_STORE" rollback ;;
  restart) ;;
  nano) export SEG_MODEL="" SEG_SHA256="" ;;
  *) echo 'Usage: oci.sh deploy|restart|rollback|nano' >&2; exit 2 ;;
esac
if [[ "${1:-deploy}" != nano && -e "$MODEL_STORE/current.onnx" ]]; then
    target=$(realpath "$MODEL_STORE/current.onnx")
    [[ $(dirname "$target") == "$(realpath "$MODEL_STORE")" ]]
    digest=$(sha256sum "$target" | cut -d' ' -f1)
    [[ $(basename "$target") == "$digest.onnx" ]]
    export SEG_MODEL="/registry/$digest.onnx" SEG_SHA256="$digest"
fi
docker compose run --rm --no-deps engine python -c 'from bottle_volume.api import ready; print(ready())'
docker compose up -d --force-recreate --wait --wait-timeout 90
curl -fsS "http://127.0.0.1:${PORT:-8000}/ready"
