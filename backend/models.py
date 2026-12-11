from typing import List, Optional

from pydantic import BaseModel


class Product(BaseModel):
    """A product of the Furniro catalog (same fields as FullStack's `products` table)."""

    id: str
    sku: str
    name: str
    description: str
    category: str
    base_price: float  # without VAT, as stored by FullStack
    tax_rate: float  # 21 = 21 %
    stock: int
    status: str  # ACTIVE | INACTIVE
    # --- Datos enriquecidos (vienen de data/enriquecimiento.csv) ---
    width_cm: Optional[float] = None
    depth_cm: Optional[float] = None
    height_cm: Optional[float] = None
    materials: List[str] = []  # el primero es el principal
    colors: List[str] = []  # el primero es el predominante
    weight_kg: Optional[float] = None

    @property
    def price_with_vat(self) -> float:
        """Price the customer sees in the shop (VAT included)."""
        return round(self.base_price * (1 + self.tax_rate / 100), 2)

    @property
    def is_active(self) -> bool:
        return self.status == "ACTIVE"

    def to_document(self) -> str:
        """Text that gets embedded.

        Only stable, descriptive information goes here. Price and stock change
        often, so they live in the metadata (and should come from FullStack's
        API in real time).
        TODO (students): this is the place to add the enriched attributes
        (dimensions, materials, colours, style, care...).
        """
        return f"{self.name}. Categoría: {self.category}. {self.description}"


class PolicyChunk(BaseModel):
    """A fragment of a policy / FAQ markdown document."""

    content: str
    source: str  # file name, e.g. envios.md
    title: str  # document title (first # heading)
    section: Optional[str] = None  # ## heading the fragment belongs to
    chunk_index: int
