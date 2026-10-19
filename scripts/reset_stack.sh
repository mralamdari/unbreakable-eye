#!/usr/bin/env bash
set -euo pipefail

COMPOSE_FILES="-f docker-compose.yml -f docker-compose.gpu.yml"

echo "This will DELETE the postgres_data volume: all customers, cameras,"
echo "embeddings, users, and zones will be gone. Models and logs are untouched."
read -p "Type 'yes' to continue: " confirm

if [ "$confirm" != "yes" ]; then
    echo "Aborted."
    exit 1
fi

docker compose $COMPOSE_FILES down -v
docker compose $COMPOSE_FILES up -d --build

echo "Done. Fresh containers, fresh volume, schema will re-init on this boot."


# Run commands
# chmod +x scripts/reset_stack.sh
# ./scripts/reset_stack.sh