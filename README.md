# LibreChat + global Nextcloud RAG gateway bundle

This bundle gives you the architecture you actually wanted:

- LibreChat stays the UI
- Nextcloud remains the source of truth
- sync + incremental indexing run locally on a schedule
- a local OpenAI-compatible gateway performs retrieval from your global index
- the gateway forwards the augmented prompt to your local llama.cpp server

Nothing in this bundle needs OpenAI's servers. "OpenAI-compatible" only means the local gateway exposes the same API shape that LibreChat expects.

## Components

- `/opt/nextcloud-rag/rag_app.py` – CLI for check/sync/index/ask/stats
- `/opt/nextcloud-rag/gateway_app.py` – local OpenAI-compatible chat gateway for LibreChat
- `/opt/nextcloud-rag/rag_core.py` – shared indexing and retrieval code
- `llama-server.service` – local llama.cpp model server
- `nextcloud-rag-sync.timer` – runs every 30 minutes
- `nextcloud-rag-gateway.service` – RAG gateway that LibreChat calls

## Install

```bash
unzip librechat_global_rag_gateway_bundle.zip
cd librechat_global_rag_gateway_bundle
chmod +x install.sh
./install.sh
cp /opt/nextcloud-rag/.env.example /opt/nextcloud-rag/.env
nano /opt/nextcloud-rag/.env
```

Then start the services:

```bash
systemctl enable --now llama-server.service
systemctl enable --now nextcloud-rag-sync.timer
systemctl enable --now nextcloud-rag-gateway.service
```

## First run

```bash
source /opt/nextcloud-rag/.venv/bin/activate
python /opt/nextcloud-rag/rag_app.py --env /opt/nextcloud-rag/.env sync-index
python /opt/nextcloud-rag/rag_app.py --env /opt/nextcloud-rag/.env stats
python /opt/nextcloud-rag/rag_app.py --env /opt/nextcloud-rag/.env ask "Was ist in der Wissensbasis?"
```

## LibreChat wiring

Copy `librechat.yaml` into your LibreChat repo and merge `docker-compose.override.snippet.yml` into your existing `docker-compose.override.yml`.

Add the variables from `librechat.env.append.example` to LibreChat's `.env`.

The important line is:

```env
RAG_GATEWAY_BASE_URL=http://host.docker.internal:8090/v1
```

Then restart LibreChat:

```bash
cd /opt/librechat/LibreChat
docker compose down
docker compose up -d
```

In the UI, choose the model labeled **Local Global RAG**.

## Notes

- This bundle does not populate LibreChat's built-in "My files" panel.
- Retrieval is global and independent from a single chat window.
- Deleted files are removed from the active index.
- Only new or changed files are reprocessed and re-embedded.
