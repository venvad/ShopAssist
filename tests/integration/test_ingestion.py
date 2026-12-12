from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient, models

from shopassist.config import Settings
from shopassist.infra.db import Pool
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.ingestion.pipeline import (
    CatalogCounts,
    IngestDeps,
    IngestionError,
    IngestReport,
    ReviewCounts,
    ingest,
    ingest_catalog,
    switch_aliases,
)
from shopassist.retrieval.embedder import FakeEmbedder
from shopassist.retrieval.sparse import FakeSparseEncoder

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PRODUCTS = FIXTURES / "products.jsonl"
REVIEWS = FIXTURES / "reviews.jsonl"


@pytest.fixture
def deps(pool: Pool, qdrant: AsyncQdrantClient) -> IngestDeps:
    return IngestDeps(CatalogRepository(pool), qdrant, FakeEmbedder(), FakeSparseEncoder())


async def _run(deps: IngestDeps, settings: Settings, version: int) -> IngestReport:
    return await ingest(
        deps,
        version,
        PRODUCTS,
        REVIEWS,
        qdrant_settings=settings.qdrant,
        review_cap=settings.ingest.max_reviews_per_product,
    )


async def _payloads(client: AsyncQdrantClient, collection: str) -> list[dict[str, Any]]:
    points, _ = await client.scroll(collection, limit=1000, with_payload=True)
    return [point.payload or {} for point in points]


async def test_first_run_loads_the_review_based_product_set(
    deps: IngestDeps, settings: Settings
) -> None:
    report = await _run(deps, settings, 1)

    assert report.products == 30
    assert report.unpriced_products == 3
    assert report.rejected["products"] == {
        "greater_than_equal:price": 1,
        "int_type:rating_number": 1,
        "json_invalid": 1,
        "missing:parent_asin": 1,
        "missing:title": 1,
        "not_in_products_file": 1,
    }
    assert report.reviews == ReviewCounts(kept=153, capped=4, duplicate=3, dropped_no_product=4)
    assert report.catalog == CatalogCounts(written=30, unchanged=0)
    assert report.points == {"products_v1": 30, "reviews_v1": 153}
    assert report.aliases_created == ["products", "reviews"]
    # Products without reviews (B0FIX00031, B0FIX00032) aren't part of the product set.
    assert await deps.catalog.get_many(["B0FIX00031", "B0FIX00032"]) == {}


async def test_rerunning_a_version_is_idempotent(deps: IngestDeps, settings: Settings) -> None:
    await _run(deps, settings, 1)

    report = await _run(deps, settings, 1)

    assert report.catalog == CatalogCounts(written=0, unchanged=30)
    assert report.points == {"products_v1": 30, "reviews_v1": 153}
    assert report.aliases_created == []
    assert (await deps.qdrant.count("reviews", exact=True)).count == 153


async def test_new_version_populates_new_collections_in_full(
    deps: IngestDeps, settings: Settings, qdrant: AsyncQdrantClient
) -> None:
    await _run(deps, settings, 1)

    report = await _run(deps, settings, 2)

    assert report.points == {"products_v2": 30, "reviews_v2": 153}
    assert report.catalog == CatalogCounts(written=0, unchanged=30)
    assert report.aliases_created == []
    # Existing aliases stay on v1 until `shopassist alias` moves them.
    aliases = {a.alias_name: a.collection_name for a in (await qdrant.get_aliases()).aliases}
    assert aliases == {"products": "products_v1", "reviews": "reviews_v1"}


async def test_alias_switch_moves_both_aliases(
    deps: IngestDeps, settings: Settings, qdrant: AsyncQdrantClient
) -> None:
    await _run(deps, settings, 1)
    await _run(deps, settings, 2)

    await switch_aliases(qdrant, settings.qdrant, 2)

    aliases = {a.alias_name: a.collection_name for a in (await qdrant.get_aliases()).aliases}
    assert aliases == {"products": "products_v2", "reviews": "reviews_v2"}
    assert (await qdrant.count("products", exact=True)).count == 30


async def test_alias_switch_to_missing_version_fails(
    settings: Settings, qdrant: AsyncQdrantClient
) -> None:
    with pytest.raises(IngestionError, match="products_v7"):
        await switch_aliases(qdrant, settings.qdrant, 7)


async def test_unpriced_products_have_no_price_in_the_payload(
    deps: IngestDeps, settings: Settings, qdrant: AsyncQdrantClient
) -> None:
    await _run(deps, settings, 1)

    payloads = {p["asin"]: p for p in await _payloads(qdrant, "products_v1")}

    assert "price" not in payloads["B0FIX00028"]
    assert payloads["B0FIX00001"]["price"] == 129.99
    stored = await deps.catalog.get_many(["B0FIX00028"])
    assert stored["B0FIX00028"].price is None


async def test_reviews_are_capped_most_helpful_first_and_duplicates_collapse(
    deps: IngestDeps, settings: Settings, qdrant: AsyncQdrantClient
) -> None:
    await _run(deps, settings, 1)

    by_product: dict[str, int] = {}
    for payload in await _payloads(qdrant, "reviews_v1"):
        by_product[payload["asin"]] = by_product.get(payload["asin"], 0) + 1

    assert by_product["B0FIX00001"] == 8
    assert by_product["B0FIX00002"] == 5  # 3 of its rows appear twice in the file
    assert "B0FIX00033" not in by_product  # its product row was rejected


async def test_collections_have_hybrid_vectors_quantization_and_indexes(
    deps: IngestDeps, settings: Settings, qdrant: AsyncQdrantClient
) -> None:
    await _run(deps, settings, 1)

    info = await qdrant.get_collection("products_v1")

    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    assert vectors["dense"].size == 1536
    assert vectors["dense"].distance == models.Distance.COSINE
    sparse = info.config.params.sparse_vectors or {}
    assert sparse["bm25"].modifier == models.Modifier.IDF
    assert isinstance(info.config.quantization_config, models.ScalarQuantization)
    assert set(info.payload_schema) == {"asin", "price"}
    assert set((await qdrant.get_collection("reviews_v1")).payload_schema) == {"asin"}


async def test_catalog_only_upserts_every_valid_product(pool: Pool) -> None:
    catalog = CatalogRepository(pool)

    report = await ingest_catalog(catalog, PRODUCTS)

    # The 30 reviewed products plus the 2 without reviews; the 5 bad rows are rejected.
    assert report.products == 32
    assert report.catalog == CatalogCounts(written=32, unchanged=0)
    assert sum(report.rejected["products"].values()) == 5


async def test_failed_review_index_cannot_be_promoted(
    deps: IngestDeps, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _run(deps, settings, 1)
    upsert = deps.qdrant.upsert

    async def fail_on_reviews(collection: str, **kwargs: Any) -> None:
        if collection == "reviews_v2":
            msg = "failed writing reviews"
            raise RuntimeError(msg)
        await upsert(collection, **kwargs)

    monkeypatch.setattr(deps.qdrant, "upsert", fail_on_reviews)
    with pytest.raises(RuntimeError, match="failed writing reviews"):
        await _run(deps, settings, 2)
    with pytest.raises(IngestionError, match="incomplete"):
        await switch_aliases(deps.qdrant, settings.qdrant, 2)
    aliases = {a.alias_name: a.collection_name for a in (await deps.qdrant.get_aliases()).aliases}
    assert aliases == {"products": "products_v1", "reviews": "reviews_v1"}

    # Re-running the same version repairs it and unlocks alias promotion.
    monkeypatch.setattr(deps.qdrant, "upsert", upsert)
    await _run(deps, settings, 2)
    await switch_aliases(deps.qdrant, settings.qdrant, 2)
    aliases = {a.alias_name: a.collection_name for a in (await deps.qdrant.get_aliases()).aliases}
    assert aliases == {"products": "products_v2", "reviews": "reviews_v2"}


async def test_failed_embedding_cannot_publish_a_catalog_or_aliases(
    deps: IngestDeps, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(deps.embedder, "embed", AsyncMock(side_effect=RuntimeError("unavailable")))
    with pytest.raises(RuntimeError, match="unavailable"):
        await _run(deps, settings, 1)
    assert await deps.catalog.list_asins() == []
    assert not (await deps.qdrant.get_aliases()).aliases


async def test_reindex_updates_changed_product_price_in_catalog_and_new_version(
    deps: IngestDeps, settings: Settings, tmp_path: Path
) -> None:
    await _run(deps, settings, 1)
    changed = tmp_path / "changed.jsonl"
    changed.write_text(PRODUCTS.read_text().replace("129.99", "149.99", 1))

    report = await ingest(deps, 2, changed, REVIEWS, qdrant_settings=settings.qdrant, review_cap=8)

    assert report.catalog == CatalogCounts(written=1, unchanged=29)
    [updated] = (await deps.catalog.get_many(["B0FIX00001"])).values()
    assert str(updated.price) == "149.99"
    payloads = {p["asin"]: p for p in await _payloads(deps.qdrant, "products_v2")}
    assert payloads["B0FIX00001"]["price"] == 149.99
    aliases = {a.alias_name: a.collection_name for a in (await deps.qdrant.get_aliases()).aliases}
    assert aliases == {"products": "products_v1", "reviews": "reviews_v1"}


async def test_no_matching_products_leaves_both_stores_empty(
    deps: IngestDeps, settings: Settings, tmp_path: Path
) -> None:
    products = tmp_path / "products.jsonl"
    products.write_text('{"parent_asin":"unrelated","title":"Unreviewed"}\n')
    with pytest.raises(IngestionError, match="No valid products"):
        await ingest(deps, 1, products, REVIEWS, qdrant_settings=settings.qdrant, review_cap=8)
    assert not (await deps.qdrant.get_collections()).collections
    assert not await deps.catalog.list_asins()
