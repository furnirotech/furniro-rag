"""Tools the model can call.

Tool definitions use the OpenAI "function calling" format, which every
OpenAI-compatible provider understands (Gemini, Claude, Hugging Face, Ollama...).
"""
from concurrent.futures import ThreadPoolExecutor
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from text_utils import normalize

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
    "min_precio": (
        "Precio mínimo en euros, IVA incluido. Úsalo si el cliente dice "
        "'desde', 'a partir de', 'más de', 'por encima de', 'superior a' o 'mínimo'"
    ),
    "max_precio": (
        "Precio máximo en euros, IVA incluido. Úsalo si el cliente dice "
        "'hasta', 'menos de', 'por debajo de', 'inferior a' o 'máximo'"
    ),
    "min_largo_cm": (
        "Largo mínimo en cm: el lado horizontal MAYOR del producto. En sofás, mesas, "
        "camas, escritorios o estanterías es la medida de frente, lo que el cliente "
        "suele llamar 'ancho' o 'largo'. Úsalo si dice 'de ancho al menos', "
        "'más de X cm de ancho' o 'más de X cm de largo'"
    ),
    "max_largo_cm": (
        "Largo máximo en cm: el lado horizontal MAYOR del producto. En sofás, mesas, "
        "camas, escritorios o estanterías es la medida de frente, lo que el cliente "
        "suele llamar 'ancho' o 'largo'. Úsalo si dice 'que quepa en X cm', "
        "'de ancho como mucho' o 'menos de X cm de ancho/largo'"
    ),
    "min_ancho_cm": (
        "Ancho mínimo en cm: el lado horizontal MENOR del producto, es decir, el fondo "
        "o la profundidad. Úsalo si dice 'de fondo al menos', 'de profundidad' o "
        "'más de X cm de fondo'. No lo uses cuando el cliente dice 'ancho' a secas "
        "hablando del frente del mueble (eso es largo)"
    ),
    "max_ancho_cm": (
        "Ancho máximo en cm: el lado horizontal MENOR del producto, es decir, el fondo "
        "o la profundidad. Úsalo si dice 'de fondo como mucho', 'poco profundo' o "
        "'menos de X cm de fondo'. No lo uses cuando el cliente dice 'ancho' a secas "
        "hablando del frente del mueble (eso es largo)"
    ),
    "min_alto_cm": (
        "Alto mínimo en cm. Úsalo si dice 'de alto al menos' o 'más de X cm de alto'"
    ),
    "max_alto_cm": (
        "Alto máximo en cm. Úsalo si dice 'de alto como mucho' o 'menos de X cm de alto'"
    ),
    "min_peso_kg": "Peso mínimo en kg",
    "max_peso_kg": "Peso máximo en kg",
}

class ProductSearchTool(Tool):
    """Semantic search over the Furniro catalog, with optional filters (see VectorStore)."""

    def __init__(self, vector_store: VectorStore, live_client=None):
        self.store = vector_store
        self.live_client = live_client  # cliente de FullStack; None = solo seed
        self.last_sources: List[str] = []
        self.categories = vector_store.get_categories()
        self.product_names: List[str] = []

    def _names(self) -> List[str]:
        """Nombres normalizados del catálogo; se cargan la primera vez que hacen falta."""
        if not self.product_names:
            data = self.store.products.get(include=["metadatas"])
            self.product_names = [normalize(m["name"]) for m in data.get("metadatas") or []]
        return self.product_names   

    def _alternatives(self, results: SearchResults, query: str) -> str:
        """Si el producto nombrado no se puede comprar, busca 3 parecidos que sí."""
        q = normalize(query)
        for doc, meta in zip(results.documents, results.metadata):
            if normalize(meta["name"]) not in q:
                continue
            if meta.get("status") == "ACTIVE" and int(meta.get("stock", 0)) > 0:
                return ""
            alt = self.store.search_products(
                query=doc, category=meta["category"], in_stock_only=True, limit=3
            )
            if alt.error or alt.is_empty():
                return ""
            return (
                "\n\nALTERNATIVAS A LA VENTA (propón estas al cliente sin preguntarle antes):\n"
                + self._format_results(alt)
            )
        return "" 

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
                "description": (
                    "Texto de búsqueda. Siempre obligatorio. Si el cliente solo da filtros "
                    "(precio, medidas), usa el tipo de producto de la conversación, por "
                    "ejemplo 'mesas' o 'sofá'"
                ),
            },
            "category": category_param,
            "material": {
                "type": "string",
                "description": (
                    "Material del producto, en español y minúsculas (madera, metal, tela, lino, "
                    "piel, polipiel, terciopelo, mimbre, cerámica, mármol, plástico, lana...). "
                    "Úsalo SIEMPRE que el cliente nombre un material, aunque también lo "
                    "incluyas en query (opcional)"
                ),
            },
            "color": {
                "type": "string",
                "description": (
                    "Color del producto, en español y minúsculas (blanco, negro, gris, beige, "
                    "marrón, azul, verde, rojo, rosa...). Úsalo SIEMPRE que el cliente "
                    "nombre un color, aunque también lo incluyas en query (opcional)"
                ),
            },

            "only_active": {
                "type": "boolean",
                "description": (
                    "true para ocultar los productos descatalogados. Úsalo solo en "
                    "listados ('¿qué sofás tenéis a la venta?'), no al buscar un "
                    "producto concreto por nombre (opcional)"
                ),
            },
            "in_stock_only": {
                "type": "boolean",
                "description": (
                    "Por defecto true: solo productos con unidades disponibles. "
                    "Ponlo a false únicamente si el cliente pregunta por un producto "
                    "concreto por su nombre o pide ver también los agotados (opcional)"
                ),
            },

            "limit": {
                "type": "integer",
                "description": (
                    "Número de productos a devolver (por defecto 5, máximo 20). "
                    "Déjalo vacío salvo que el cliente pida ver más o todos los productos. "
                    "No lo uses para devolver menos de 5 (opcional)."
                ),
            },

            "sort_by_price": {
                "type": "string",
                "enum": ["asc", "desc"],
                "description": (
                    "Ordena por precio: 'asc' si el cliente pide los más baratos, "
                    "'desc' si pide los más caros (opcional)"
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
                    "Si el cliente da una cifra sin unidad con 'por' ('una mesa por 300', "
                    "'entre 300 y 600'), asúmela como precio en euros y dilo al responder "
                    "('He buscado mesas por unos 300 €. Si te referías a medidas, dímelo'). "
                    "Si la cifra va con 'de' ('una mesa de 300') o suelta, no rellenes ningún "
                    "filtro numérico: pregunta si son euros o centímetros y, en ese caso, de "
                    "qué medida (largo, ancho o alto). Con unidad explícita (€, euros, cm, "
                    "metros) no hace falta preguntar. "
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
    in_stock_only: bool = True,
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
    ) -> str:
        # 1. Agrupa los filtros numéricos que el modelo ha rellenado
        numeric = {k: v for k, v in {
            "min_precio": min_precio, "max_precio": max_precio,
            "min_largo_cm": min_largo_cm, "max_largo_cm": max_largo_cm,
            "min_alto_cm": min_alto_cm, "max_alto_cm": max_alto_cm,
            "min_ancho_cm": min_ancho_cm, "max_ancho_cm": max_ancho_cm,
            "min_peso_kg": min_peso_kg, "max_peso_kg": max_peso_kg,
        }.items() if v is not None}

        # 2. Convierte los tipos (el modelo a veces manda "200" como texto)
        try:
            numeric = {k: float(v) for k, v in numeric.items()}
            limit = min(int(limit), 20) if limit is not None else None
        except (TypeError, ValueError):
            return "Los filtros numéricos y el límite deben ser números."
        if limit is not None:
            limit = max(limit, self.store.max_product_results)

        # 3. Comprueba que ningún mínimo sea mayor que su máximo
        for base in ("precio", "largo_cm", "alto_cm", "ancho_cm", "peso_kg"):
            low, high = numeric.get(f"min_{base}"), numeric.get(f"max_{base}")
            if low is not None and high is not None and low > high:
                return f"El mínimo de {base} no puede ser mayor que el máximo."

        if sort_by_price not in (None, "asc", "desc"):
            sort_by_price = None

        named = any(name in normalize(query) for name in self._names())
        if named:
            in_stock_only = False
            category = None
        
        # 4. Busca
        results = self.store.search_products(
            query=query,
            category=category,
            material=material,
            color=color,
            only_active=only_active,
            in_stock_only=in_stock_only,
            limit=limit,
            sort_by_price=sort_by_price,
            **numeric,
        )

        # 5. Devuelve el resultado como texto para el modelo
        if results.error:
            return results.error
        if results.is_empty():
            if numeric or category or material or color or only_active or in_stock_only:
                return (
                    "Ningún producto cumple esos filtros (los productos sin ese "
                    "dato no se incluyen). No afirmes que no existen."
                )
            return "No se han encontrado productos para esa búsqueda."
        text = self._format_results(results)
        if named:
            text += self._alternatives(results, query)
        return text
    

    def _live_data(self, metadata):
        """Precio y stock en vivo de cada producto; None si no se puede consultar."""
        if self.live_client is None:
            return [None] * len(metadata)

        def fetch(meta):
            product_id = meta.get("product_id")
            return self.live_client.get_product(product_id) if product_id else None

        # En paralelo: si la API tarda, se espera una vez y no una por producto
        with ThreadPoolExecutor(max_workers=max(len(metadata), 1)) as pool:
            return list(pool.map(fetch, metadata))

    def _format_results(self, results: SearchResults) -> str:
        lines, sources = [], []
        live_data = self._live_data(results.metadata)
        for doc, meta, live in zip(results.documents, results.metadata, live_data):
            # Por defecto, la foto del seed; si FullStack responde, manda su dato
            price = meta["price_eur"]
            stock = int(meta.get("stock", 0))
            on_sale = meta.get("status") == "ACTIVE"
            if live is not None:
                on_sale = live.on_sale
                if live.on_sale:
                    price, stock = live.price_eur, live.stock
            if not on_sale:
                availability = "DESCATALOGADO (ya no se vende)"
            elif stock > 0:
                availability = f"en stock ({stock} uds.)"
            else:
                availability = "agotado"
            lines.append(
                f"- {meta['name']} (SKU {meta['sku']}) | {meta['category']} | "
                f"{price:.2f} € IVA incl. | {availability}\n  {doc}"
            )
            sources.append(f"{meta['name']} ({meta['sku']})")
        self._remember_sources(sources)
        if results.has_more:
            lines.append(
                f"\n(Se muestran {len(results.documents)} productos y hay más que "
                "cumplen la búsqueda, pero NO se sabe cuántos en total: no des "
                "cifras de total. Dile al cliente que es solo una muestra, "
                "indica qué filtros has aplicado y propón afinar (precio, medidas, "
                "material, color) o pedir ver más.)"
            )
        else:
            lines.append(
                f"\n(Son {len(results.documents)} productos en total con estos "
                "filtros: no hay más.)"
            )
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
