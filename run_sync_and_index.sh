#!/usr/bin/env bash
set -euo pipefail
source /opt/nextcloud-rag/.venv/bin/activate
python /opt/nextcloud-rag/rag_app.py --env /opt/nextcloud-rag/.env sync-index
