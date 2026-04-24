#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_core import (ENV_PATH, format_sync_result, load_config, load_documents,
                      run_sync_index, search_chunks, build_augmented_messages,
                      load_search_state, extract_user_text)
import requests


def cmd_check_remote(args: argparse.Namespace) -> None:
    from rag_core import NextcloudSync
    cfg = load_config(Path(args.env) if args.env else None)
    changed, remote_files, reason = NextcloudSync(cfg).check_remote_changed()
    payload = {"changed": changed, "reason": reason, "supported_files": len(remote_files), "files": remote_files}
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    raise SystemExit(1 if changed else 0)


def cmd_sync(args: argparse.Namespace) -> None:
    from rag_core import NextcloudSync
    cfg = load_config(Path(args.env) if args.env else None)
    syncer = NextcloudSync(cfg)
    remote_files = syncer.list_remote_files()
    result = syncer.sync(remote_files)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_index(args: argparse.Namespace) -> None:
    from rag_core import incremental_index
    cfg = load_config(Path(args.env) if args.env else None)
    result = incremental_index(cfg)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_sync_index(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.env) if args.env else None)
    result = run_sync_index(cfg, force=args.force)
    print(format_sync_result(result))


def cmd_ask(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.env) if args.env else None)
    contexts = search_chunks(cfg, args.question)
    context_blocks = []
    for item in contexts:
        context_blocks.append(f"[Source: {item['source']} | Chunk: {item['chunk_index']}]\n{item['text']}")
    payload = {
        "model": cfg.model_name,
        "messages": [
            {"role": "system", "content": cfg.rag_system_prompt + "\n\nRetrieved context:\n" + ("\n\n".join(context_blocks) if context_blocks else "No relevant retrieved context.")},
            {"role": "user", "content": args.question},
        ],
        "stream": False,
    }
    resp = requests.post(cfg.llm_base_url.rstrip('/') + '/chat/completions', headers={"Content-Type": "application/json", "Authorization": f"Bearer {cfg.llm_api_key}"}, json=payload, timeout=300)
    resp.raise_for_status()
    data = resp.json()
    answer = data["choices"][0]["message"]["content"]
    print("Answer:
")
    print(answer)
    print("
Sources:
")
    for item in contexts:
        print(f"- {item['source']} (chunk {item['chunk_index']})")


def cmd_list_sources(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.env) if args.env else None)
    docs = load_documents(cfg).get("documents", {})
    for source in sorted(docs):
        print(source)


def cmd_stats(args: argparse.Namespace) -> None:
    cfg = load_config(Path(args.env) if args.env else None)
    docs = load_documents(cfg).get("documents", {})
    active_chunks = 0
    try:
        _, metadata = load_search_state(cfg)
        active_chunks = len(metadata)
    except Exception:
        pass
    print(json.dumps({"documents": len(docs), "active_chunks": active_chunks, "local_files": sum(1 for _ in cfg.local_sync_dir.rglob('*') if _.is_file())}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Incremental Nextcloud -> global RAG pipeline")
    parser.add_argument("--env", help="Path to .env file", default=str(ENV_PATH))
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check-remote")
    p.set_defaults(func=cmd_check_remote)

    p = sub.add_parser("sync")
    p.set_defaults(func=cmd_sync)

    p = sub.add_parser("index")
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("sync-index")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_sync_index)

    p = sub.add_parser("ask")
    p.add_argument("question")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("list-sources")
    p.set_defaults(func=cmd_list_sources)

    p = sub.add_parser("stats")
    p.set_defaults(func=cmd_stats)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
