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
    has_more: bool = False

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

    def cut(self, n: int) -> "SearchResults":
        """Keep the first n results; has_more says whether there were more."""
        return SearchResults(
            documents=self.documents[:n],
            metadata=self.metadata[:n],
            distances=self.distances[:n],
            error=self.error,
            has_more=len(self.documents) > n,
        )


class VectorStore:
    """ChromaDB storage with two collections.

    - `products`: one document per product (Product.to_document()), with
      sku, name, category, price, stock and status as metadata.
    - `policies`: chunks of the policy / FAQ markdown files.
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
        max_product_results: int = 5,
        max_sort_candidates: int = 50,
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
        self.max_product_results = max_product_results
        self.max_sort_candidates = max_sort_candidates
        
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
            "largo_cm": p.largo_cm,
            "ancho_cm": p.ancho_cm,
            "alto_cm": p.alto_cm,
            "peso_kg": p.peso_kg,
        }
        for key, value in optional.items():
            if value is not None:
                metadata[key] = value
        for m in p.materiales:
            metadata[f"material_{normalize(m)}"] = True
        for c in p.colores:
            metadata[f"color_{normalize(c)}"] = True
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

    def search_products(
        self,
        # la llamada pasa a ser keyword-only
        query: str,
        *,
        category: Optional[str] = None,
        material: Optional[str] = None,
        color: Optional[str] = None,
        only_active: bool = False,
        in_stock_only: bool = False,
        limit: Optional[int] = None,
        max_largo_cm: Optional[float] = None,
        min_largo_cm: Optional[float] = None,
        max_alto_cm: Optional[float] = None,
        min_alto_cm: Optional[float] = None,
        max_ancho_cm: Optional[float] = None,
        min_ancho_cm: Optional[float] = None,
        min_peso_kg: Optional[float] = None,
        max_peso_kg: Optional[float] = None,
        min_precio: Optional[float] = None,
        max_precio: Optional[float] = None,
        sort_by_price: Optional[str] = None,
    ) -> SearchResults:
        """Semantic search over products, with optional metadata filters."""
        filters: List[Dict[str, Any]] = []
        if category:
            # Chroma filters are exact: the model may send "sofás" when the
            # index stores "Sofás", so resolve against real categories first.
            filters.append({"category": self._resolve_category(category) or category})
        if only_active:
            filters.append({"status": "ACTIVE"})
        if material:
            filters.append({f"material_{normalize(material)}": True})
        if color:
            filters.append({f"color_{normalize(color)}": True})
        if in_stock_only:
            filters.append({"stock": {"$gt": 0}})
            filters.append({"status": "ACTIVE"})
        ranges = {
            "price_eur": (min_precio, max_precio),
            "largo_cm": (min_largo_cm, max_largo_cm),
            "alto_cm": (min_alto_cm, max_alto_cm),
            "ancho_cm": (min_ancho_cm, max_ancho_cm),
            "peso_kg": (min_peso_kg, max_peso_kg),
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
        wanted = limit or self.max_product_results

        wanted = limit or self.max_product_results
        n = self.max_sort_candidates if sort_by_price else wanted + 1
        results = self._query(self.products, query, where, n)
        # The threshold only discards unrelated searches; a category or range already narrows it.
        filtered = bool(category) or any(
            x is not None for pair in ranges.values() for x in pair
        )
        if self.max_distance > 0 and not filtered and not results.error:
            results = results.keep_closer_than(self.max_distance)
        if sort_by_price and not results.error:
            results = results.keep_closer_than(self.max_distance)
        if sort_by_price and not results.error:
            orden = sorted(
                range(len(results.documents)),
                key=lambda i: results.metadata[i]["price_eur"],
                reverse=(sort_by_price == "desc"),
            )
            results = SearchResults(
                documents=[results.documents[i] for i in orden],
                metadata=[results.metadata[i] for i in orden],
                distances=[results.distances[i] for i in orden],
            )
        return results.cut(wanted)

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

    def _resolve_category(self, category: str) -> Optional[str]:
        """Map a category to its canonical form in the index (case-insensitive)."""
        target = category.strip().casefold()
        for known in self.get_categories():
            if known.casefold() == target:
                return known
        return None

    def get_counts(self) -> Dict[str, int]:
        return {
            "products": self.products.count(),
            "policy_chunks": self.policies.count(),
        }
