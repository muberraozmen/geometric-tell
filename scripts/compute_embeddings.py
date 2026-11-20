"""Embed every turn text in a corpus database, storing vectors in its sidecar file.

corpus/corpus.db -> corpus/corpus.embeddings.db (embeddings.py). Only texts not yet stored for
the model are embedded, so rerunning after more generation adds just the new texts. Every
flag is required.

    uv run python scripts/compute_embeddings.py --db corpus/corpus.db --embedding-model <OpenRouter id> \
        --batch-size 64 --max-concurrency 4
"""

import argparse
import asyncio
import logging
from pathlib import Path

from geometric_tell.config import EmbedderConfig
from geometric_tell.corpus import load_conversations, open_corpus
from geometric_tell.embeddings import get_embeddings, sidecar_path


async def _main(args: argparse.Namespace) -> None:
    cfg = EmbedderConfig(model=args.embedding_model, batch_size=args.batch_size)
    await open_corpus(args.db)
    texts = [t.text for c in load_conversations() for t in c.turns]
    added = await get_embeddings(args.db, cfg, texts, args.max_concurrency)
    print(f"{added} new vectors for {cfg.model} stored in {sidecar_path(args.db)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed a corpus's turn texts into its sidecar embeddings file.")
    parser.add_argument("--db", type=Path, required=True, help="SQLite corpus database, e.g. corpus/corpus.db")
    parser.add_argument("--embedding-model", required=True, help="OpenRouter embedding model ID; names the embedder")
    parser.add_argument("--batch-size", type=int, required=True, help="texts per embeddings request")
    parser.add_argument("--max-concurrency", type=int, required=True, help="embedding requests at once")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("geometric_tell").setLevel(logging.INFO)
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
