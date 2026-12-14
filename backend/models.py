from typing import List, Optional

from pydantic import BaseModel

def _num(value: float) -> str:
    """45.0 -> '45', 4.5 -> '4,5' (como se escribe en español)."""
    return f"{value:g}".replace(".", ",")

STOCK_NOTES = ["Agotado.", "Agotada.", "Ya no se vende."]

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
    largo_cm: Optional[float] = None
    ancho_cm: Optional[float] = None
    alto_cm: Optional[float] = None
    materiales: List[str] = []  # el primero es el principal
    colores: List[str] = []  # el primero es el predominante
    peso_kg: Optional[float] = None
    montaje: Optional[bool] = None  # True si hay que montarlo
    plazas: Optional[int] = None  # nº de plazas (sofás, mesas)
    componentes: dict = {}  # piezas de un conjunto: {"sillón": {"unidades": 2, "largo_cm": 80, ...}}

    @property
    def price_with_vat(self) -> float:
        """Price the customer sees in the shop (VAT included)."""
        return round(self.base_price * (1 + self.tax_rate / 100), 2)

    @property
    def is_active(self) -> bool:
        return self.status == "ACTIVE"

    def to_document(self) -> str:
        """Texto que se convierte en embedding.

        Solo información descriptiva y estable. Precio y stock cambian y
        viajan en los metadatos. Los datos enriquecidos se añaden solo si existen.
        """
        description = self.description
        for note in STOCK_NOTES:
            description = description.replace(note, "")
        parts = [f"{self.name}. Categoría: {self.category}. {description.strip()}"]
        if self.materiales:
            parts.append(f"Materiales: {', '.join(self.materiales)}.")
        if self.colores:
            parts.append(f"Colores: {', '.join(self.colores)}.")
        medidas = [
            f"{_num(valor)} cm de {nombre}"
            for valor, nombre in (
                (self.largo_cm, "largo"),
                (self.ancho_cm, "ancho (profundidad)"),
                (self.alto_cm, "alto"),
            )
            if valor is not None
        ]
        if medidas:
            parts.append(f"Medidas: {', '.join(medidas)}.")
        if self.componentes:
            piezas = []
            for nombre, p in self.componentes.items():
                dims = " x ".join(
                    _num(p[k]) for k in ("largo_cm", "ancho_cm", "alto_cm") if p.get(k) is not None
                )
                piezas.append(f"{p.get('unidades', 1)} {nombre} ({dims} cm)")
            parts.append(f"Incluye: {'; '.join(piezas)}.")
        
        if self.peso_kg is not None:
            parts.append(f"Peso: {_num(self.peso_kg)} kg.")
        return " ".join(parts)


class PolicyChunk(BaseModel):
    """A fragment of a policy / FAQ markdown document."""

    content: str
    source: str  # file name, e.g. envios.md
    title: str  # document title (first # heading)
    section: Optional[str] = None  # ## heading the fragment belongs to
    chunk_index: int
