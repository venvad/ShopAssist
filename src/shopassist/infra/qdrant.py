"""The single Qdrant client per process, and the collection layout ingestion writes."""

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from qdrant_client import AsyncQdrantClient, models

from shopassist.config import QdrantSettings
from shopassist.domain.models import SparseVector


@asynccontextmanager
async def create_client(settings: QdrantSettings) -> AsyncIterator[AsyncQdrantClient]:
    """Create the shared client for the app's lifetime; no connection is made until first use."""
    client = AsyncQdrantClient(
        url=settings.url,
        api_key=settings.api_key.get_secret_value() or None,
        # Skip the background version probe so init makes no network calls or stderr warnings.
        check_compatibility=False,
    )
    try:
        yield client
    finally:
        await client.close()


async def ping(client: AsyncQdrantClient) -> None:
    await client.get_collections()


DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"
PRODUCT_INDEXES: Mapping[str, models.PayloadSchemaType] = {
    "asin": models.PayloadSchemaType.KEYWORD,
    "price": models.PayloadSchemaType.FLOAT,
}
REVIEW_INDEXES: Mapping[str, models.PayloadSchemaType] = {
    "asin": models.PayloadSchemaType.KEYWORD,
}


def versioned_collection(alias: str, version: int) -> str:
    """The collection an alias points to for one index version, for example `products_v2`."""
    return f"{alias}_v{version}"


async def ensure_collection(
    client: AsyncQdrantClient,
    name: str,
    dense_size: int,
    indexes: Mapping[str, models.PayloadSchemaType],
) -> None:
    """Create the collection if missing and mark it incomplete until indexing finishes.

    Re-running an interrupted version resets the marker and ensures payload indexes, so a failed
    run can be repaired in place while incomplete builds stay blocked from alias promotion.
    """
    if not await client.collection_exists(name):
        await client.create_collection(
            name,
            vectors_config={
                DENSE_VECTOR: models.VectorParams(
                    size=dense_size, distance=models.Distance.COSINE, on_disk=True
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
            quantization_config=models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8, quantile=0.99, always_ram=True
                )
            ),
            metadata={"ingest_complete": False},
        )
    else:
        await client.update_collection(name, metadata={"ingest_complete": False})
    for field_name, schema in indexes.items():
        await client.create_payload_index(name, field_name, field_schema=schema, wait=True)


def build_point(
    point_id: str, dense: list[float], sparse: SparseVector, payload: dict[str, object]
) -> models.PointStruct:
    return models.PointStruct(
        id=point_id,
        vector={
            DENSE_VECTOR: dense,
            SPARSE_VECTOR: models.SparseVector(
                indices=list(sparse.indices), values=list(sparse.values)
            ),
        },
        payload=payload,
    )


async def set_aliases(client: AsyncQdrantClient, targets: Mapping[str, str]) -> None:
    """Create or move every alias in `targets` (alias -> collection) in one atomic request.

    Searches never see an alias missing, or products and reviews on different versions.
    """
    existing = {a.alias_name for a in (await client.get_aliases()).aliases}
    operations: list[models.AliasOperations] = []
    for alias, collection in targets.items():
        if alias in existing:
            operations.append(
                models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias))
            )
        operations.append(
            models.CreateAliasOperation(
                create_alias=models.CreateAlias(collection_name=collection, alias_name=alias)
            )
        )
    await client.update_collection_aliases(change_aliases_operations=operations)
