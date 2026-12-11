import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings
from models import PolicyChunk, Product

from text_utils import normalize

logger = logging.getLogger(__name__)


@dataclass
class SearchResults:
    """Container for search results with metadata"""

    documents: List[str]
    metadata: List[Dict[str, Any]]
    distances: List[float]
    error: Optional[str] = None

    @classmethod
    def from_chroma(cls, chroma_results: Dict) -> "SearchResults":
        """Create SearchResults from ChromaDB query results"""
        return cls(
            documents=(
                chroma_results["documents"][0] if chroma_results["documents"] else []
            ),
            metadata=(
                chroma_results["metadatas"][0] if chroma_results["metadatas"] else []
            ),
            distances=(
                chroma_results["distances"][0] if chroma_results["distances"] else []
            ),
        )

    @classmethod
    def empty(cls, error_msg: str) -> "SearchResults":
        """Create empty results with error message"""
        return cls(documents=[], metadata=[], distances=[], error=error_msg)

    def is_empty(self) -> bool:
        """Check if results are empty"""
        return len(self.documents) == 0

    def keep_closer_than(self, max_distance: float) -> "SearchResults":
        """Drop the results whose cosine distance is greater than `max_distance`."""
        keep = [i for i, d in enumerate(self.distances) if d <= max_distance]
        return SearchResults(
            documents=[self.documents[i] for i in keep],
            metadata=[self.metadata[i] for i in keep],
            distances=[self.distances[i] for i in keep],
        )


class VectorStore:
    """ChromaDB storage with two collections.

    - `products`: one document per product (Product.to_document()), with
      sku, name, category, price, stock and status as metadata.
    - `policies`: chunks of the policy / FAQ markdown files.

    TODO (students): add filterable metadata (width_cm, material, colour...)
    and use Chroma's operators ($lte, $gte, $and) in `search_products`.
    """

    PRODUCTS = "products"
    POLICIES = "policies"

    def __init__(
        self,
        chroma_path: str,
        embedding_function,
        max_results: int = 5,
        embedding_signature: str = "",
        max_distance: float = 0,
    ):
        """`embedding_signature` (provider:model) is stored with each collection:
        if it changes, the old vectors are useless and the collection is rebuilt."""
        self.max_results = max_results
        # Products farther than this (cosine distance) are not returned. 0 = off.
        self.max_distance = max_distance
        self.embedding_function = embedding_function
        self.embedding_signature = embedding_signature
        self.client = chromadb.PersistentClient(
            path=chroma_path, settings=Settings(anonymized_telemetry=False)
        )
        self.products = self._create_collection(self.PRODUCTS)
        self.policies = self._create_collection(self.POLICIES)

    def _create_collection(self, name: str):
        """Create or get a ChromaDB collection (cosine distance).

        If it was built with another embedding model, delete it: the app then
        sees an empty index and rebuilds it on startup.
        """
        metadata = {"hnsw:space": "cosine", "embedding": self.embedding_signature}
        try:
            collection = self.client.get_or_create_collection(
                name=name,
                embedding_function=self.embedding_function,  # type: ignore[arg-type]
                metadata=metadata,
            )
            stored = (collection.metadata or {}).get("embedding", "")
            if stored == self.embedding_signature or collection.count() == 0:
                return collection
        except ValueError:  # Chroma: "Embedding function conflict"
            pass
        logger.warning("Collection %s used other embeddings: rebuilding it", name)
        self.client.delete_collection(name)
        return self.client.create_collection(
            name=name,
            embedding_function=self.embedding_function,  # type: ignore[arg-type]
            metadata=metadata,
        )

    # ------------------------------------------------------------- writing ---

    def add_products(self, products: List[Product]):
        """Index products (upsert by SKU, so it can be re-run safely)."""
        if not products:
            return
        self.products.upsert(
            ids=[p.sku for p in products],
            documents=[p.to_document() for p in products],
            metadatas=[self._product_metadata(p) for p in products],
        )

    @staticmethod
    def _product_metadata(p: Product) -> Dict[str, Any]:
        """Metadata saved with each product.

        Chroma does not accept None (nor lists) as a value, so a measure the
        product does not have is simply left out.
        """
        metadata: Dict[str, Any] = {
            "sku": p.sku,
            "product_id": p.id,
            "name": p.name,
            "category": p.category,
            "price_eur": p.price_with_vat,
            "stock": p.stock,
            "status": p.status,
        }
        optional = {
            "width_cm": p.width_cm,
            "depth_cm": p.depth_cm,
            "height_cm": p.height_cm,
            "weight_kg": p.weight_kg,
            "material": p.materials[0] if p.materials else None,
            "color": p.colors[0] if p.colors else None,
        }
        for key, value in optional.items():
            if value is not None:
                metadata[key] = value
        return metadata

    def add_policy_chunks(self, chunks: List[PolicyChunk]):
        """Index policy chunks (upsert by file + position)."""
        if not chunks:
            return
        self.policies.upsert(
            ids=[f"{c.source}#{c.chunk_index}" for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "source": c.source,
                    "title": c.title,
                    "section": c.section or "",
                    "chunk_index": c.chunk_index,
                }
                for c in chunks
            ],
        )

    def clear_all_data(self):
        """Delete and recreate both collections"""
        for name in (self.PRODUCTS, self.POLICIES):
            try:
                self.client.delete_collection(name)
            except Exception:
                pass
        self.products = self._create_collection(self.PRODUCTS)
        self.policies = self._create_collection(self.POLICIES)

    # ------------------------------------------------------------- reading ---

    def search_products( #la llamada pasa a ser keyword-only
        self,
        query: str,
        *,
        category: Optional[str] = None,
        material: Optional[str] = None,
        color: Optional[str] = None,
        only_active: bool = False,
        limit: Optional[int] = None,
        max_width_cm: Optional[float] = None,
        min_width_cm: Optional[float] = None,
        max_height_cm: Optional[float] = None,
        min_height_cm: Optional[float] = None,
        max_depth_cm: Optional[float] = None,
        min_depth_cm: Optional[float] = None,
        min_weight_kg: Optional[float] = None,
        max_weight_kg: Optional[float] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
    ) -> SearchResults:
        """Semantic search over products, with optional metadata filters."""
        filters: List[Dict[str, Any]] = []
        if category:
            filters.append({"category": category})
        if only_active:
            filters.append({"status": "ACTIVE"})
        if material:
            filters.append({"material": normalize(material)})
        if color:
            filters.append({"color": normalize(color)})

        ranges = {
            "price_eur": (min_price, max_price),
            "width_cm": (min_width_cm, max_width_cm),
            "height_cm": (min_height_cm, max_height_cm),
            "depth_cm": (min_depth_cm, max_depth_cm),
            "weight_kg": (min_weight_kg, max_weight_kg),
        }

        for key, (low, high) in ranges.items():
            if low is not None:
                filters.append({key: {"$gte": low}})
            if high is not None:
                filters.append({key: {"$lte": high}})

        where = None
        if len(filters) == 1:
            where = filters[0]
        elif filters:
            where = {"$and": filters}
        results = self._query(self.products, query, where, limit)
        if self.max_distance > 0 and not results.error:
            results = results.keep_closer_than(self.max_distance)
        return results

    def search_policies(self, query: str, limit: Optional[int] = None) -> SearchResults:
        """Semantic search over the policy / FAQ chunks."""
        return self._query(self.policies, query, None, limit)

    def _query(self, collection, query: str, where, limit) -> SearchResults:
        try:
            count = collection.count()
            if count == 0:
                return SearchResults.empty("No hay datos indexados")
            results = collection.query(
                query_texts=[query],
                n_results=min(limit or self.max_results, count),
                where=where,
            )
            return SearchResults.from_chroma(results)
        except Exception as e:
            return SearchResults.empty(f"Search error: {str(e)}")

    def get_categories(self) -> List[str]:
        """Distinct categories present in the index"""
        data = self.products.get(include=["metadatas"])
        return sorted({m["category"] for m in data.get("metadatas") or []})

    def get_counts(self) -> Dict[str, int]:
        return {
            "products": self.products.count(),
            "policy_chunks": self.policies.count(),
        }
