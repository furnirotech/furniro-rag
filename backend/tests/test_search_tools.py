from search_tools import PolicySearchTool, ProductSearchTool, ToolManager


def test_product_search_finds_product(indexed_store):
    tool = ProductSearchTool(indexed_store)
    text = tool.execute(query="sillón de terciopelo azul")
    assert "Sillón Grifo" in text
    assert "Sillón Grifo (FUR-SIL-005)" in tool.last_sources


def test_product_search_shows_vat_price_and_discontinued(indexed_store):
    tool = ProductSearchTool(indexed_store)
    text = tool.execute(query="silla de director plegable negra")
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
