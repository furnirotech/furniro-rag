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
        return {
            "type": "function",
            "function": {
                "name": "search_products",
                "description": (
                    "Busca productos del catálogo de Furniro por descripción, "
                    "nombre, tipo de mueble, color o material. Devuelve nombre, "
                    "SKU, categoría, precio con IVA, stock y si sigue a la venta."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Qué busca el cliente, en lenguaje natural",
                        },
                        "category": category_param,
                        "min_price": {
                        "type": "number",
                        "description": (
                            "Precio mínimo en euros, IVA incluido. Úsalo si el cliente dice "
                            "'desde', 'a partir de', 'más de', 'inferior', 'inferior a' o 'mínimo' (opcional)"
                        ),
                    },
                    "max_price": {
                        "type": "number",
                        "description": (
                            "Precio máximo en euros, IVA incluido. Úsalo si el cliente dice "
                            "'hasta', 'menos de', 'por debajo de', 'máximo', 'superior' o 'superior a'  (opcional)"
                        ),
                    },
                    },
                    "required": ["query"],
                },
            },
        }

    def execute(
    self,
    query: str,
    category: Optional[str] = None,
    min_price: Optional[float] = None,
    max_price: Optional[float] = None,
) -> str:
        if min_price is not None and max_price is not None and min_price > max_price:
            return "El precio mínimo no puede ser mayor que el máximo."
        results = self.store.search_products(
            query=query,
            category=category,
            min_price=min_price,
            max_price=max_price,
        )
        if results.error:
            return results.error
        if results.is_empty():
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
        self.last_sources = sources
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
        self.last_sources = sources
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
