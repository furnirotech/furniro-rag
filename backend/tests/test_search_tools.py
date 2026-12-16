from search_tools import PolicySearchTool, ProductSearchTool, ToolManager
import inspect

import pytest
from vector_store import VectorStore


def test_product_search_finds_product(indexed_store):
    tool = ProductSearchTool(indexed_store)
    text = tool.execute(query="sillón de terciopelo azul")
    assert "Sillón Grifo" in text
    assert "Sillón Grifo (FUR-SIL-005)" in tool.last_sources


def test_product_search_shows_vat_price_and_discontinued(indexed_store):
    tool = ProductSearchTool(indexed_store)
    text = tool.execute(query="silla de director plegable negra", in_stock_only=False)
    assert "Silla Tilo" in text
    assert "DESCATALOGADO" in text
    assert "€ IVA incl." in text


def test_category_filter(indexed_store):
    results = indexed_store.search_products("madera", category="Mesas")
    assert results.metadata
    assert {m["category"] for m in results.metadata} == {"Mesas"}


def test_category_enum_in_tool_definition(indexed_store):
    definition = ProductSearchTool(indexed_store).get_tool_definition()
    params = definition["function"]["parameters"]["properties"]
    assert "Sofás" in params["category"]["enum"]


def test_policy_search(indexed_store):
    tool = PolicySearchTool(indexed_store)
    text = tool.execute(query="cuánto cuesta el envío")
    assert "8 €" in text


def test_tool_manager_sources_and_unknown_tool(indexed_store):
    manager = ToolManager()
    manager.register_tool(ProductSearchTool(indexed_store))
    manager.register_tool(PolicySearchTool(indexed_store))
    assert len(manager.get_tool_definitions()) == 2
    manager.execute_tool("search_products", query="sofá de lino beige")
    assert manager.get_last_sources()
    manager.reset_sources()
    assert manager.get_last_sources() == []
    assert "not found" in manager.execute_tool("nope")

def test_price_filters(indexed_store):
    metas = indexed_store.products.get(include=["metadatas"])["metadatas"]
    prices = sorted(m["price_eur"] for m in metas)
    low, high = prices[len(prices) // 4], prices[3 * len(prices) // 4]

    # el almacén solo devuelve productos dentro del rango
    results = indexed_store.search_products(
        "mueble", min_precio=low, max_precio=high, limit=20
    )
    assert results.metadata
    assert all(low <= m["price_eur"] <= high for m in results.metadata)

    # la herramienta acepta los números como texto y no da error
    tool = ProductSearchTool(indexed_store)
    text = tool.execute(query="mueble", min_precio=str(low), max_precio=str(high))
    assert "deben ser números" not in text
    assert tool.last_sources

    # validaciones y mensaje cuando los filtros no dejan ningún producto
    assert "no puede ser mayor" in tool.execute(
        query="sofá", min_precio=500, max_precio=100
    )
    assert "deben ser números" in tool.execute(query="sofá", max_precio="barato")
    assert "Ningún producto cumple esos filtros" in tool.execute(
        query="sofá", max_precio=1
    )

@pytest.fixture
def furniture_store(test_config, fake_embedding):
    """Store con productos hechos a mano, con medidas, material y color."""
    store = VectorStore(
        test_config.CHROMA_PATH, fake_embedding, 5, embedding_signature="fake"
    )

    def meta(sku, name, category, price, status="ACTIVE", stock=5, **extra):
        return {"sku": sku, "name": name, "category": category,
                "price_eur": price, "stock": stock, "status": status, **extra}

    products = [
        meta("T-A", "Sofá Nube", "Sofás", 400.0, largo_cm=150.0, alto_cm=85.0,
             ancho_cm=90.0, material_lino=True, color_beige=True),
        meta("T-B", "Sofá Roca", "Sofás", 900.0, largo_cm=250.0, alto_cm=80.0,
             ancho_cm=100.0, material_cuero=True, color_negro=True),
        meta("T-C", "Mesa Roble", "Mesas", 600.0, largo_cm=180.0, alto_cm=75.0,
             ancho_cm=95.0, material_madera=True, color_marron=True),
        meta("T-D", "Sofá Sin Medidas", "Sofás", 300.0, stock=0,
             material_lino=True, color_beige=True),
        meta("T-E", "Sofá Antiguo", "Sofás", 200.0, status="INACTIVE",
             material_pino=True, color_blanco=True),
    ]
    store.products.upsert(
        ids=[m["sku"] for m in products],
        documents=[m["name"] for m in products],
        metadatas=products,
    )
    return store


def _skus(results):
    return {m["sku"] for m in results.metadata}


def test_size_material_and_colour_filters(furniture_store):
    s = furniture_store.search_products

    # medidas: máximos, mínimos y rangos
    assert _skus(s("sofá", max_largo_cm=200, limit=20)) == {"T-A", "T-C"}
    assert _skus(s("sofá", min_largo_cm=200, limit=20)) == {"T-B"}
    assert _skus(s("sofá", min_largo_cm=140, max_largo_cm=200, limit=20)) == {"T-A", "T-C"}
    assert _skus(s("sofá", max_alto_cm=80, limit=20)) == {"T-B", "T-C"}
    assert _skus(s("sofá", max_largo_cm=200, max_ancho_cm=90, limit=20)) == {"T-A"}

    # material y color se normalizan: mayúsculas y tildes no importan
    assert _skus(s("sofá", material="Lino", limit=20)) == {"T-A", "T-D"}
    assert _skus(s("sofá", color="Marrón", limit=20)) == {"T-C"}
    assert _skus(s("sofá", material="lino", max_largo_cm=200, limit=20)) == {"T-A"}

    # un producto sin medida queda fuera de cualquier filtro de medida (T-D).
    # Si se implementa la mejora 12, este assert deberá cambiar.
    assert "T-D" not in _skus(s("sofá", max_largo_cm=1000, limit=20))

    # only_active oculta los descatalogados
    assert "T-E" in _skus(s("sofá", limit=20))
    assert "T-E" not in _skus(s("sofá", only_active=True, limit=20))

    # los filtros son keyword-only
    with pytest.raises(TypeError):
        furniture_store.search_products("sofá", "Sofás")


def test_tool_filters_by_size_and_material(furniture_store):
    tool = ProductSearchTool(furniture_store)
    text = tool.execute(query="sofá", max_largo_cm="200", material="lino")
    assert "Sofá Nube" in text
    assert "Sofá Roca" not in text and "Sofá Sin Medidas" not in text
    assert "Ningún producto cumple esos filtros" in tool.execute(
        query="sofá", max_largo_cm=100
    )


def test_tool_schema_matches_execute(furniture_store):
    tool = ProductSearchTool(furniture_store)
    schema = tool.get_tool_definition()["function"]["parameters"]
    assert schema["required"] == ["query"]
    assert set(schema["properties"]) == set(inspect.signature(tool.execute).parameters)

def test_sources_accumulate_across_calls_and_reset(indexed_store):
    manager = ToolManager()
    manager.register_tool(ProductSearchTool(indexed_store))

    manager.execute_tool("search_products", query="sofá de lino beige")
    first = list(manager.get_last_sources())
    assert first

    manager.execute_tool("search_products", query="mesa de comedor de madera")
    second = manager.get_last_sources()

    # the second call must not erase the sources of the first one
    assert all(source in second for source in first)
    assert len(second) >= len(first)
    # no duplicates
    assert len(second) == len(set(second))

    manager.reset_sources()
    assert manager.get_last_sources() == []

def test_in_stock_only_filter(furniture_store):
    search = furniture_store.search_products
    assert "T-D" in _skus(search("sofá", limit=20))  # without the filter it appears
    in_stock = _skus(search("sofá", in_stock_only=True, limit=20))
    assert "T-D" not in in_stock
    assert {"T-A", "T-B"} <= in_stock


def test_tool_in_stock_only(furniture_store):
    tool = ProductSearchTool(furniture_store)
    text = tool.execute(query="sofá", in_stock_only=True, limit=20)
    assert "Sofá Nube" in text
    assert "Sofá Sin Medidas" not in text

def test_has_more_when_limit_is_smaller_than_matches(furniture_store):
    search = furniture_store.search_products
    few = search("sofá", limit=2)
    assert len(few.documents) == 2
    assert few.has_more is True
    everything = search("sofá", limit=20)
    assert everything.has_more is False


def test_tool_warns_when_there_are_more_results(furniture_store):
    furniture_store.max_product_results = 2   # force the cut
    tool = ProductSearchTool(furniture_store)
    text = tool.execute(query="sofá")
    assert "hay más" in text
    assert "Se muestran 2 productos" in text

def test_has_more_when_limit_is_smaller_than_matches(furniture_store):
    results = furniture_store.search_products("sofá", limit=2)
    assert len(results.documents) == 2
    assert results.has_more is True


def test_no_has_more_when_everything_fits(furniture_store):
    results = furniture_store.search_products("sofá", limit=10)
    assert results.has_more is False


def test_tool_warns_when_there_are_more_results(furniture_store):
    furniture_store.max_product_results = 2
    text = ProductSearchTool(furniture_store).execute(query="sofá")
    assert "hay más" in text
    assert "Se muestran 2 productos" in text