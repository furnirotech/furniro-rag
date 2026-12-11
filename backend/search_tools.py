"""Tools the model can call.

Tool definitions use the OpenAI "function calling" format, which every
OpenAI-compatible provider understands (Gemini, Claude, Hugging Face, Ollama...).
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from vector_store import SearchResults, VectorStore


class Tool(ABC):
    """Abstract base class for all tools"""

    @abstractmethod
    def get_tool_definition(self) -> Dict[str, Any]:
        """Return the tool definition (OpenAI function-calling format)"""

    @abstractmethod
    def execute(self, *args: Any, **kwargs: Any) -> str:
        """Execute the tool with given parameters"""

    def _remember_sources(self, sources: List[str]) -> None:
        """Add this call's sources to the ones already collected in this query."""
        for source in sources:
            if source not in self.last_sources:
                self.last_sources.append(source)

NUMERIC_FILTERS = {
    "min_price": (
        "Precio mínimo en euros, IVA incluido. Úsalo si el cliente dice "
        "'desde', 'a partir de', 'más de', 'por encima de', 'superior a' o 'mínimo'"
    ),
    "max_price": (
        "Precio máximo en euros, IVA incluido. Úsalo si el cliente dice "
        "'hasta', 'menos de', 'por debajo de', 'inferior a' o 'máximo'"
    ),
    "min_width_cm": (
        "Ancho mínimo en cm. Úsalo si dice 'de ancho al menos' o 'más de X cm de ancho'"
    ),
    "max_width_cm": (
        "Ancho máximo en cm. Úsalo si dice 'que quepa en', 'de ancho como mucho' "
        "o 'menos de X cm de ancho'"
    ),
    "min_height_cm": (
        "Alto mínimo en cm. Úsalo si dice 'de alto al menos' o 'más de X cm de alto'"
    ),
    "max_height_cm": (
        "Alto máximo en cm. Úsalo si dice 'de alto como mucho' o 'menos de X cm de alto'"
    ),
    "min_depth_cm": (
        "Fondo (profundidad) mínimo en cm. Úsalo si dice 'de fondo al menos' "
        "o 'más de X cm de fondo'"
    ),
    "max_depth_cm": (
        "Fondo (profundidad) máximo en cm. Úsalo si dice 'de fondo como mucho' "
        "o 'menos de X cm de fondo'"
    ),
    "min_weight_kg": "Peso mínimo en kg",
    "max_weight_kg": "Peso máximo en kg",
}

class ProductSearchTool(Tool):
    """Semantic search over the Furniro catalog.

    TODO (students): add filters the model can fill from the question, e.g.
    max_price, max_width_cm, material, colour... (see VectorStore).
    """

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources: List[str] = []
        self.categories = vector_store.get_categories()

    def get_tool_definition(self) -> Dict[str, Any]:
        category_param: Dict[str, Any] = {
            "type": "string",
            "description": "Categoría para filtrar (opcional)",
        }
        if self.categories:
            category_param["enum"] = self.categories

        properties: Dict[str, Any] = {
            "query": {
                "type": "string",
                "description": "Qué busca el cliente, en lenguaje natural",
            },
            "category": category_param,
            "material": {
                "type": "string",
                "description": "Material principal, en español y minúsculas (opcional)",
            },
            "color": {
                "type": "string",
                "description": "Color predominante, en español y minúsculas (opcional)",
            },
            "only_active": {
                "type": "boolean",
                "description": (
                    "true para ocultar los productos descatalogados. Úsalo solo en "
                    "listados ('¿qué sofás tenéis a la venta?'), no al buscar un "
                    "producto concreto por nombre (opcional)"
                ),
            },
            "limit": {
                "type": "integer",
                "description": (
                    "Máximo de productos a devolver, hasta 20. Úsalo solo si el "
                    "cliente pide ver más (opcional)"
                ),
            },
        }
        properties.update({
            name: {"type": "number", "description": f"{desc} (opcional)"}
            for name, desc in NUMERIC_FILTERS.items()
        })

        return {
            "type": "function",
            "function": {
                "name": "search_products",
                "description": (
                    "Busca productos del catálogo de Furniro por descripción, "
                    "nombre, tipo de mueble, color o material, y permite filtrar "
                    "por precio (en euros, IVA incluido) y medidas (en centímetros; "
                    "si el cliente habla en metros, conviértelo: 2 m = 200). "
                    "Devuelve nombre, SKU, categoría, precio con IVA, stock y si "
                    "sigue a la venta."
                ),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": ["query"],
                },
            },
        }

    def execute(
    self,
    query: str,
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
) -> str:
        # 1. Agrupa los filtros numéricos que el modelo ha rellenado
        numeric = {k: v for k, v in {
            "min_price": min_price, "max_price": max_price,
            "min_width_cm": min_width_cm, "max_width_cm": max_width_cm,
            "min_height_cm": min_height_cm, "max_height_cm": max_height_cm,
            "min_depth_cm": min_depth_cm, "max_depth_cm": max_depth_cm,
            "min_weight_kg": min_weight_kg, "max_weight_kg": max_weight_kg,
        }.items() if v is not None}

        # 2. Convierte los tipos (el modelo a veces manda "200" como texto)
        try:
            numeric = {k: float(v) for k, v in numeric.items()}
            limit = min(int(limit), 20) if limit is not None else None
        except (TypeError, ValueError):
            return "Los filtros numéricos y el límite deben ser números."

        # 3. Comprueba que ningún mínimo sea mayor que su máximo
        for base in ("price", "width_cm", "height_cm", "depth_cm", "weight_kg"):
            low, high = numeric.get(f"min_{base}"), numeric.get(f"max_{base}")
            if low is not None and high is not None and low > high:
                return f"El mínimo de {base} no puede ser mayor que el máximo."

        # 4. Busca
        results = self.store.search_products(
            query=query,
            category=category,
            material=material,
            color=color,
            only_active=only_active,
            limit=limit,
            **numeric,
        )

        # 5. Devuelve el resultado como texto para el modelo
        if results.error:
            return results.error
        if results.is_empty():
            if numeric or category or material or color or only_active:
                return (
                    "Ningún producto cumple esos filtros (los productos sin ese "
                    "dato no se incluyen). No afirmes que no existen."
                )
            return "No se han encontrado productos para esa búsqueda."
        return self._format_results(results)

    def _format_results(self, results: SearchResults) -> str:
        lines, sources = [], []
        for doc, meta in zip(results.documents, results.metadata):
            # NOTE: price and stock are a snapshot from seed.sql.
            # TODO (students): ask FullStack's API for the live values.
            if meta.get("status") != "ACTIVE":
                availability = "DESCATALOGADO (ya no se vende)"
            elif int(meta.get("stock", 0)) > 0:
                availability = f"en stock ({meta['stock']} uds.)"
            else:
                availability = "agotado"
            lines.append(
                f"- {meta['name']} (SKU {meta['sku']}) | {meta['category']} | "
                f"{meta['price_eur']:.2f} € IVA incl. | {availability}\n  {doc}"
            )
            sources.append(f"{meta['name']} ({meta['sku']})")
        # self.last_sources = sources
        self._remember_sources(sources)
        return "\n".join(lines)


class PolicySearchTool(Tool):
    """Semantic search over shop policies and FAQs (shipping, returns...)."""

    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        self.last_sources: List[str] = []

    def get_tool_definition(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "search_policies",
                "description": (
                    "Busca en las políticas y preguntas frecuentes de la tienda: "
                    "envíos, plazos, pedidos, devoluciones, garantía, montaje, "
                    "pagos y cuidado de los muebles."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "La duda del cliente sobre la tienda",
                        }
                    },
                    "required": ["query"],
                },
            },
        }

    def execute(self, query: str) -> str:
        results = self.store.search_policies(query=query)
        if results.error:
            return results.error
        if results.is_empty():
            return "No hay información sobre eso en las políticas de la tienda."
        lines, sources = [], []
        for doc, meta in zip(results.documents, results.metadata):
            label = meta["title"] + (
                f" › {meta['section']}" if meta.get("section") else ""
            )
            lines.append(f"[{label}]\n{doc}")
            if label not in sources:
                sources.append(label)
        # self.last_sources = sources
        self._remember_sources(sources)
        return "\n\n".join(lines)


class ToolManager:
    """Registers tools and executes them by name"""

    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register_tool(self, tool: Tool):
        name = tool.get_tool_definition()["function"]["name"]
        self.tools[name] = tool

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        return [tool.get_tool_definition() for tool in self.tools.values()]

    def execute_tool(self, tool_name: str, **kwargs) -> str:
        if tool_name not in self.tools:
            return f"Tool '{tool_name}' not found"
        return self.tools[tool_name].execute(**kwargs)

    def get_last_sources(self) -> List[str]:
        sources: List[str] = []
        for tool in self.tools.values():
            for source in getattr(tool, "last_sources", []):
                if source not in sources:
                    sources.append(source)
        return sources

    def reset_sources(self):
        for tool in self.tools.values():
            if hasattr(tool, "last_sources"):
                tool.last_sources = []
