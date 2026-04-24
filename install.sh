#!/usr/bin/env bash
set -euo pipefail

APP_DIR=/opt/nextcloud-rag
mkdir -p "$APP_DIR"
apt-get update
apt-get install -y python3 python3-venv python3-pip build-essential curl git

python3 -m venv "$APP_DIR/.venv"
source "$APP_DIR/.venv/bin/activate"
pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

action_copy() {
  install -m "$1" "$2" "$3"
}

action_copy 0644 rag_core.py "$APP_DIR/rag_core.py"
action_copy 0644 rag_app.py "$APP_DIR/rag_app.py"
action_copy 0644 gateway_app.py "$APP_DIR/gateway_app.py"
action_copy 0644 requirements.txt "$APP_DIR/requirements.txt"
action_copy 0644 .env.example "$APP_DIR/.env.example"
action_copy 0755 start_llama_server.sh "$APP_DIR/start_llama_server.sh"
action_copy 0755 run_sync_and_index.sh "$APP_DIR/run_sync_and_index.sh"
action_copy 0644 llama-server.service /etc/systemd/system/llama-server.service
action_copy 0644 nextcloud-rag-sync.service /etc/systemd/system/nextcloud-rag-sync.service
action_copy 0644 nextcloud-rag-sync.timer /etc/systemd/system/nextcloud-rag-sync.timer
action_copy 0644 nextcloud-rag-gateway.service /etc/systemd/system/nextcloud-rag-gateway.service

mkdir -p "$APP_DIR/data/model_data" "$APP_DIR/state" "$APP_DIR/index" "$APP_DIR/logs"
systemctl daemon-reload

echo "Installed to $APP_DIR"
echo "Next: cp $APP_DIR/.env.example $APP_DIR/.env && edit it"
echo "Then: systemctl enable --now llama-server nextcloud-rag-sync.timer nextcloud-rag-gateway.service"
