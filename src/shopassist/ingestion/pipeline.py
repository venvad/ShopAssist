"""Ingestion runs: catalog rows into Postgres, embeddings into versioned collections."""

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import structlog
from qdrant_client import AsyncQdrantClient, models

from shopassist.config import QdrantSettings
from shopassist.domain.models import Product
from shopassist.domain.ports import Embedder, SparseEncoder
from shopassist.infra import qdrant
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.ingestion.loaders import (
    Review,
    load_products,
    load_reviews,
    product_text,
    review_text,
)
from shopassist.retrieval.embedder import EMBEDDING_DIM

log = structlog.get_logger()

EMBED_BATCH_SIZE = 100
# text-embedding-3-small list price; about 4 characters per token for English text.
USD_PER_MILLION_TOKENS = 0.02
CHARS_PER_TOKEN = 4


class IngestionError(ValueError):
    """The input or requested version is unsafe to publish."""


@dataclass(frozen=True, slots=True)
class IngestDeps:
    catalog: CatalogRepository
    qdrant: AsyncQdrantClient
    embedder: Embedder
    sparse: SparseEncoder


@dataclass(frozen=True, slots=True)
class CatalogCounts:
    written: int
    unchanged: int


@dataclass(frozen=True, slots=True)
class ReviewCounts:
    kept: int
    capped: int
    duplicate: int
    dropped_no_product: int  # reviews of products rejected or missing from the products file


@dataclass(frozen=True, slots=True)
class IngestReport:
    version: int
    read: dict[str, int]
    rejected: dict[str, dict[str, int]]  # {"products": {reason: n}, "reviews": {reason: n}}
    products: int
    unpriced_products: int
    reviews: ReviewCounts
    catalog: CatalogCounts
    embedded: dict[str, int]
    points: dict[str, int]  # per collection
    vector_memory_mb_est: dict[str, float]  # int8 dense vectors in RAM: 1 byte per dimension
    aliases_created: list[str]
    duration_s: float
    estimated_cost_usd: float


@dataclass(frozen=True, slots=True)
class CatalogReport:
    read: dict[str, int]
    rejected: dict[str, dict[str, int]]
    products: int
    catalog: CatalogCounts
    duration_s: float


@dataclass(frozen=True, slots=True)
class _IndexDocument:
    point_id: str
    text: str
    payload: dict[str, object]


async def ingest(
    deps: IngestDeps,
    version: int,
    products_path: Path,
    reviews_path: Path,
    *,
    qdrant_settings: QdrantSettings,
    review_cap: int,
) -> IngestReport:
    """Load the reviewed catalog into Postgres and `*_v{version}`. Only the first build creates
    aliases; re-running a version upserts by deterministic ID and repairs an interrupted build.
    """
    started = time.monotonic()
    products_alias = qdrant_settings.products_alias
    reviews_alias = qdrant_settings.reviews_alias
    targets = {
        alias: qdrant.versioned_collection(alias, version)
        for alias in (products_alias, reviews_alias)
    }

    review_set = await asyncio.to_thread(load_reviews, reviews_path, review_cap)
    product_set = await asyncio.to_thread(load_products, products_path, review_set.by_product)
    if not_found := review_set.by_product.keys() - product_set.matched_asins:
        product_set.rejected["not_in_products_file"] += len(not_found)
    products = list(product_set.products.values())
    reviews = [r for p in products for r in review_set.by_product[p.asin]]

    if not products or not reviews:
        msg = "No valid products with reviews. Check the input files."
        raise IngestionError(msg)

    product_docs = [_product_doc(p) for p in products]
    review_docs = [_review_doc(r) for r in reviews]
    points = {
        targets[products_alias]: await _index_collection(
            deps, targets[products_alias], product_docs, qdrant.PRODUCT_INDEXES
        ),
        targets[reviews_alias]: await _index_collection(
            deps, targets[reviews_alias], review_docs, qdrant.REVIEW_INDEXES
        ),
    }
    catalog_written = await deps.catalog.upsert_many(products)
    for collection in targets.values():
        await deps.qdrant.update_collection(collection, metadata={"ingest_complete": True})
    existing = {a.alias_name for a in (await deps.qdrant.get_aliases()).aliases}
    aliases_created = []
    if not existing.intersection(targets):
        await qdrant.set_aliases(deps.qdrant, targets)
        aliases_created = list(targets)

    embedded_chars = sum(len(doc.text) for doc in (*product_docs, *review_docs))
    return IngestReport(
        version=version,
        read={"products": product_set.read, "reviews": review_set.read},
        rejected={
            "products": dict(sorted(product_set.rejected.items())),
            "reviews": dict(sorted(review_set.rejected.items())),
        },
        products=len(products),
        unpriced_products=sum(p.price is None for p in products),
        reviews=ReviewCounts(
            kept=len(reviews),
            capped=review_set.capped,
            duplicate=review_set.duplicates,
            dropped_no_product=sum(map(len, review_set.by_product.values())) - len(reviews),
        ),
        catalog=CatalogCounts(catalog_written, len(products) - catalog_written),
        embedded={"products": len(product_docs), "reviews": len(review_docs)},
        points=points,
        vector_memory_mb_est={c: round(n * EMBEDDING_DIM / 1e6, 2) for c, n in points.items()},
        aliases_created=aliases_created,
        duration_s=round(time.monotonic() - started, 2),
        estimated_cost_usd=round(
            embedded_chars / CHARS_PER_TOKEN * USD_PER_MILLION_TOKENS / 1e6, 4
        ),
    )


async def ingest_catalog(catalog: CatalogRepository, products_path: Path) -> CatalogReport:
    """Upsert every valid product row into the catalog: no review-based product set, no Qdrant."""
    started = time.monotonic()
    product_set = await asyncio.to_thread(load_products, products_path)
    products = list(product_set.products.values())
    catalog_written = await catalog.upsert_many(products)
    return CatalogReport(
        read={"products": product_set.read},
        rejected={"products": dict(sorted(product_set.rejected.items()))},
        products=len(products),
        catalog=CatalogCounts(catalog_written, len(products) - catalog_written),
        duration_s=round(time.monotonic() - started, 2),
    )


async def switch_aliases(
    client: AsyncQdrantClient, qdrant_settings: QdrantSettings, version: int
) -> dict[str, str]:
    """Move both Qdrant aliases together after verifying that the build finished."""
    targets = {
        alias: qdrant.versioned_collection(alias, version)
        for alias in (qdrant_settings.products_alias, qdrant_settings.reviews_alias)
    }
    for collection in targets.values():
        if not await client.collection_exists(collection):
            msg = f"{collection} not found. Run `shopassist ingest` first."
            raise IngestionError(msg)
        # Versions built before the completion marker remain available for rollback.
        metadata = (await client.get_collection(collection)).config.metadata or {}
        if metadata.get("ingest_complete") is False:
            msg = f"{collection} is incomplete. Re-run `shopassist ingest` for this version."
            raise IngestionError(msg)
    await qdrant.set_aliases(client, targets)
    return targets


async def _index_collection(
    deps: IngestDeps,
    collection: str,
    docs: Sequence[_IndexDocument],
    indexes: Mapping[str, models.PayloadSchemaType],
) -> int:
    """Embed and upsert `docs` into `collection`, verifying the final point count."""
    await qdrant.ensure_collection(deps.qdrant, collection, EMBEDDING_DIM, indexes)
    for number, batch in enumerate(batched(docs, EMBED_BATCH_SIZE, strict=False), start=1):
        texts = [doc.text for doc in batch]
        dense, sparse = await asyncio.gather(
            deps.embedder.embed(texts), deps.sparse.encode_documents(texts)
        )
        points = [
            qdrant.build_point(doc.point_id, d, s, doc.payload)
            for doc, d, s in zip(batch, dense, sparse, strict=True)
        ]
        await deps.qdrant.upsert(collection, points=points, wait=True)
        log.info("ingest.batch_indexed", collection=collection, batch=number, points=len(points))
    count = (await deps.qdrant.count(collection, exact=True)).count
    if count != len(docs):
        msg = f"{collection} contains {count} of {len(docs)} expected points."
        raise IngestionError(msg)
    return count


def _product_doc(product: Product) -> _IndexDocument:
    # Only what search reads: ratings, categories and listings come from Postgres.
    payload: dict[str, object] = {"asin": product.asin}
    # Omitted rather than null, so a `price <= max` filter naturally excludes unpriced products.
    if product.price is not None:
        payload["price"] = float(product.price)
    return _IndexDocument(
        str(uuid5(NAMESPACE_URL, f"product:{product.asin}")), product_text(product), payload
    )


def _review_doc(review: Review) -> _IndexDocument:
    payload: dict[str, object] = {
        "asin": review.asin,
        "rating": review.rating,
        "review_id": review.review_id,  # the source row, since the point ID is a hash of it
        "title": review.title,
        "text": review.text,
    }
    return _IndexDocument(
        str(uuid5(NAMESPACE_URL, f"review:{review.review_id}")), review_text(review), payload
    )
