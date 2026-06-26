#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [ ! -f .env ]; then
  cp .env.example .env
fi

echo "[1/5] Build Docker images..."
docker compose build

echo "[2/5] Generate demo CSV data..."
docker compose run --rm index-builder python scripts/generate_demo_data.py

echo "[3/5] Build all FAISS indexes from app/config/config.yaml..."
docker compose run --rm index-builder python scripts/build_all_indexes.py

echo "[4/5] Start PyTriton server and FastAPI gateway..."
docker compose up -d triton-server
sleep 8
docker compose up -d api
sleep 5

echo "[5/5] Test API..."
python3 scripts/test_api.py || true

echo ""
echo "Done. FastAPI: http://localhost:8000"
echo "Health: curl http://localhost:8000/health"
echo "Config: app/config/config.yaml"
echo "Logs: docker compose logs -f"
