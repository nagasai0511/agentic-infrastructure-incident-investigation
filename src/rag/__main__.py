"""CLI for building and querying the local knowledge base."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .embeddings import BGEEmbedder
from .retrieval import ingest, retrieve
from .store import ChromaStore

_ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Local incident knowledge base")
    parser.add_argument("--db", type=Path, default=_ROOT / "db")
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("ingest")
    query = subcommands.add_parser("query")
    query.add_argument("text")
    query.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()

    store = ChromaStore(args.db, BGEEmbedder(), create=args.command == "ingest")
    if args.command == "ingest":
        print(f"Indexed {ingest(_ROOT / 'knowledge_base', store)} passages.")
    else:
        passages = retrieve(store, args.text, limit=args.limit)
        print(json.dumps([asdict(item) for item in passages], indent=2))


if __name__ == "__main__":
    main()
