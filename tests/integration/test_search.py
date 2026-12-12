"""Hybrid search and `CatalogService` against Qdrant and Postgres holding the fixture catalog."""

from decimal import Decimal
from uuid import NAMESPACE_URL, uuid5

import pytest
from qdrant_client import AsyncQdrantClient

from shopassist.config import Settings
from shopassist.infra import qdrant as qdrant_layout
from shopassist.infra.db import Pool
from shopassist.infra.repositories.catalog import CatalogRepository
from shopassist.retrieval.embedder import EMBEDDING_DIM, FakeEmbedder, hashed_vector
from shopassist.retrieval.hybrid import QdrantHybridRetriever
from shopassist.retrieval.rerank import NoopReranker
from shopassist.retrieval.sparse import FakeSparseEncoder
from shopassist.services.catalog_service import CatalogService

pytestmark = pytest.mark.usefixtures("indexed_fixtures")

CANDIDATES = 20
HEADPHONES = "B0FIX00001"  # Voltix AX-210 Wireless Noise Cancelling Headphones
CHARGER = "B0FIX00005"  # Kestrel PD-65 65W USB-C GaN Charger
SWITCH = "B0FIX00017"  # Ferro SW-8 8 Port Gigabit Ethernet Switch
PROJECTOR = "B0FIX00028"  # Arden PJ-1 Mini Portable Projector, no price


def _retriever(
    client: AsyncQdrantClient,
    settings: Settings,
    embedder: FakeEmbedder | None = None,
    products_collection: str | None = None,
    reviews_collection: str | None = None,
) -> QdrantHybridRetriever:
    return QdrantHybridRetriever(
        client,
        embedder or FakeEmbedder(),
        FakeSparseEncoder(),
        products_collection or settings.qdrant.products_alias,
        reviews_collection or settings.qdrant.reviews_alias,
        CANDIDATES,
    )


async def test_finds_product_by_exact_model_number(
    qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    asins = await _retriever(qdrant, settings).search_products("PD-65")

    assert asins[0] == CHARGER


async def test_finds_product_by_paraphrase_with_shared_words(
    qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    asins = await _retriever(qdrant, settings).search_products("gigabit switch with 8 ports")

    assert asins[0] == SWITCH


async def test_finds_product_by_paraphrase_without_shared_words(
    qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    query = "quieter flights, calmer commute"  # no word appears in any fixture product
    # The fake embedder can't relate words it hasn't seen together, so the test scripts the
    # vector a real embedding model would place near the headphones. BM25 finds nothing.
    title_vector = hashed_vector("Voltix AX-210 Wireless Noise Cancelling Headphones")
    retriever = _retriever(qdrant, settings, FakeEmbedder(scripted={query: title_vector}))

    asins = await retriever.search_products(query)

    assert asins[0] == HEADPHONES


async def test_finds_unpriced_products_only_without_price_limit(
    qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    retriever = _retriever(qdrant, settings)

    assert PROJECTOR in await retriever.search_products("Arden PJ-1 projector")
    assert PROJECTOR not in await retriever.search_products("Arden PJ-1 projector", max_price=1000)


async def test_price_limit_applies_inside_both_prefetches(
    qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    """The only affordable match ranks below the top 20, yet it's still found.

    Filtering only the fused top 20 would return nothing here.
    """
    collection = "price_filter_test"
    await qdrant_layout.ensure_collection(
        qdrant, collection, EMBEDDING_DIM, qdrant_layout.PRODUCT_INDEXES
    )
    texts = {f"B0EXPENSE{i:02d}": "studio headphones studio headphones" for i in range(25)}
    texts["B0CHEAP001"] = "headphones"
    texts["B0NOPRICE1"] = "studio headphones"
    prices = dict.fromkeys(texts, 300.0) | {"B0CHEAP001": 25.0}
    del prices["B0NOPRICE1"]
    dense = await FakeEmbedder().embed(list(texts.values()))
    sparse = await FakeSparseEncoder().encode_documents(list(texts.values()))
    points = [
        qdrant_layout.build_point(
            str(uuid5(NAMESPACE_URL, asin)),
            d,
            s,
            {"asin": asin} | ({"price": prices[asin]} if asin in prices else {}),
        )
        for asin, d, s in zip(texts, dense, sparse, strict=True)
    ]
    await qdrant.upsert(collection, points=points, wait=True)
    retriever = _retriever(qdrant, settings, products_collection=collection)

    assert await retriever.search_products("studio headphones", max_price=50) == ["B0CHEAP001"]


async def test_review_search_stays_within_the_given_products(
    qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    reviews = await _retriever(qdrant, settings).search_reviews("battery life", [HEADPHONES])

    assert reviews
    assert {review.asin for review in reviews} == {HEADPHONES}
    assert all(review.text and 1 <= review.rating <= 5 for review in reviews)


async def test_catalog_service_returns_catalog_products_within_the_price_limit(
    pool: Pool, qdrant: AsyncQdrantClient, settings: Settings
) -> None:
    service = CatalogService(_retriever(qdrant, settings), CatalogRepository(pool), NoopReranker())

    products = await service.search_products("wireless headphones", top_k=3, max_price=150)

    assert len(products) == 3
    assert products[0].asin == HEADPHONES
    assert products[0].title == "Voltix AX-210 Wireless Noise Cancelling Headphones"
    assert all(p.price is not None and p.price <= Decimal(150) for p in products)
