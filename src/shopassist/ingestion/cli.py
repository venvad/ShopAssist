"""`shopassist` command line: the composition root for batch jobs.

shopassist ingest --version N [--products PATH] [--reviews PATH]
shopassist ingest --catalog-only --products PATH
shopassist alias --version N
shopassist seed-inventory
"""

import argparse
import asyncio
import json
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from openai import AsyncOpenAI

from shopassist.config import MissingAPIKeyError, Settings
from shopassist.domain.ports import Embedder, SparseEncoder
from shopassist.infra import db, qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.infra.repositories.inventory import InventoryRepository
from shopassist.ingestion.pipeline import (
    IngestDeps,
    IngestionError,
    ingest,
    ingest_catalog,
    switch_aliases,
)
from shopassist.ingestion.seed_inventory import WAREHOUSES, seed_inventory
from shopassist.observability.logging import configure_logging
from shopassist.retrieval.embedder import FakeEmbedder, OpenAIEmbedder
from shopassist.retrieval.sparse import BM25Encoder, FakeSparseEncoder

EMBEDDING_RETRIES = 3


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "ingest" and not args.catalog_only and args.version is None:
        parser.error("ingest needs --version N (or --catalog-only)")
    settings = Settings()
    configure_logging(settings.log.level, settings.app_version)
    try:
        report = asyncio.run(_run(args, settings))
    except (IngestionError, FileNotFoundError, MissingAPIKeyError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1
    # One line after the JSON log lines, so `tail -1 | jq` reads it.
    sys.stdout.write(json.dumps(report) + "\n")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shopassist")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_cmd = commands.add_parser("ingest", help="load products and reviews")
    ingest_cmd.add_argument(
        "--version",
        type=_parse_positive_int,
        help="index version N for products_vN/reviews_vN",
    )
    ingest_cmd.add_argument("--products", type=Path, help="defaults to DATA__PRODUCTS_PATH")
    ingest_cmd.add_argument("--reviews", type=Path, help="defaults to DATA__REVIEWS_PATH")
    ingest_cmd.add_argument(
        "--catalog-only", action="store_true", help="only upsert catalog.products (no Qdrant)"
    )

    alias_cmd = commands.add_parser("alias", help="point the aliases at version N")
    alias_cmd.add_argument("--version", type=_parse_positive_int, required=True)

    commands.add_parser("seed-inventory", help="seed warehouse stock for every catalog product")
    return parser


def _parse_positive_int(value: str) -> int:
    version = int(value)
    if version < 1:
        msg = "must be 1 or more"
        raise argparse.ArgumentTypeError(msg)
    return version


async def _run(args: argparse.Namespace, settings: Settings) -> object:
    """Run one command, opening only the clients it uses."""
    if args.command == "alias":
        async with qdrant.create_client(settings.qdrant) as client:
            return {"aliases": await switch_aliases(client, settings.qdrant, args.version)}
    if args.command == "seed-inventory":
        async with db.create_pool(settings.db) as pool:
            inserted = await seed_inventory(CatalogRepository(pool), InventoryRepository(pool))
            return {"warehouses": len(WAREHOUSES), "stock_rows_inserted": inserted}
    products_path = args.products or Path(settings.data.products_path)
    if args.catalog_only:
        async with db.create_pool(settings.db) as pool:
            return asdict(await ingest_catalog(CatalogRepository(pool), products_path))
    reviews_path = args.reviews or Path(settings.data.reviews_path)
    async with (
        _encoders(settings) as (embedder, sparse),
        db.create_pool(settings.db) as pool,
        qdrant.create_client(settings.qdrant) as client,
    ):
        deps = IngestDeps(CatalogRepository(pool), client, embedder, sparse)
        report = await ingest(
            deps,
            args.version,
            products_path,
            reviews_path,
            qdrant_settings=settings.qdrant,
            review_cap=settings.ingest.max_reviews_per_product,
        )
        return asdict(report)


@asynccontextmanager
async def _encoders(settings: Settings) -> AsyncIterator[tuple[Embedder, SparseEncoder]]:
    if settings.llm.fake:
        yield FakeEmbedder(), FakeSparseEncoder()
        return
    settings.require_api_keys("OPENAI_API_KEY")
    api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
    async with AsyncOpenAI(api_key=api_key, max_retries=EMBEDDING_RETRIES) as openai_client:
        yield OpenAIEmbedder(openai_client), await BM25Encoder.load()
