from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from rag_core import load_config, build_augmented_messages

cfg = load_config(Path('/opt/nextcloud-rag/.env'))
app = FastAPI(title='Local Global RAG Gateway')


def _check_auth(authorization: str | None) -> None:
    if cfg.gateway_api_key == '':
        return
    expected = f'Bearer {cfg.gateway_api_key}'
    if authorization != expected:
        raise HTTPException(status_code=401, detail='Unauthorized')


@app.get('/health')
def health() -> dict[str, Any]:
    return {'ok': True, 'model': cfg.model_name}


@app.get('/v1/models')
def models(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _check_auth(authorization)
    return {
        'object': 'list',
        'data': [
            {
                'id': 'local-rag',
                'object': 'model',
                'created': 0,
                'owned_by': 'local-rag-gateway',
            }
        ],
    }


@app.post('/v1/chat/completions')
async def chat_completions(request: Request, authorization: str | None = Header(default=None)):
    _check_auth(authorization)
    body = await request.json()
    messages = body.get('messages', [])
    if not isinstance(messages, list):
        raise HTTPException(status_code=400, detail='messages must be a list')

    augmented_messages, contexts = build_augmented_messages(cfg, messages)
    upstream_payload = dict(body)
    upstream_payload['model'] = cfg.model_name
    upstream_payload['messages'] = augmented_messages

    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {cfg.llm_api_key}',
    }
    stream = bool(body.get('stream', False))

    if stream:
        def generate():
            with requests.post(cfg.llm_base_url.rstrip('/') + '/chat/completions', headers=headers, json=upstream_payload, stream=True, timeout=(30, 600)) as resp:
                try:
                    resp.raise_for_status()
                except requests.HTTPError as exc:
                    detail = resp.text[:1000]
                    raise RuntimeError(f'Upstream error: {exc} :: {detail}') from exc
                for chunk in resp.iter_content(chunk_size=None):
                    if chunk:
                        yield chunk
        return StreamingResponse(generate(), media_type='text/event-stream')

    try:
        resp = requests.post(cfg.llm_base_url.rstrip('/') + '/chat/completions', headers=headers, json=upstream_payload, timeout=600)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f'Upstream llama.cpp request failed: {exc}') from exc

    data = resp.json()
    if cfg.append_sources and contexts:
        source_names = []
        for item in contexts:
            src = item['source']
            if src not in source_names:
                source_names.append(src)
        source_block = '

Sources: ' + ', '.join(source_names)
        try:
            data['choices'][0]['message']['content'] += source_block
        except Exception:
            pass
    return JSONResponse(data)
