"""Tests del precio y stock en vivo en ProductSearchTool (sin red)."""

from fullstack_client import LiveProduct
from search_tools import ProductSearchTool

QUERY = "sillón de terciopelo azul"


class FakeLiveClient:
    """Cliente falso de FullStack: responde lo que se le diga, sin internet."""

    def __init__(self, data):
        self.data = data  # {product_id: LiveProduct}; lo que falte devuelve None
        self.asked = []

    def get_product(self, product_id):
        self.asked.append(product_id)
        return self.data.get(product_id)


def _top_product(indexed_store):
    return indexed_store.search_products(QUERY, limit=1).metadata[0]


def _line(text, name):
    return next(l for l in text.splitlines() if l.startswith(f"- {name} "))


def test_usa_precio_y_stock_en_vivo(indexed_store):
    meta = _top_product(indexed_store)
    live = LiveProduct(on_sale=True, price_eur=99.0, stock=3)
    tool = ProductSearchTool(indexed_store, FakeLiveClient({meta["product_id"]: live}))
    line = _line(tool.execute(query=QUERY), meta["name"])
    assert "99.00 € IVA incl." in line
    assert "en stock (3 uds.)" in line


def test_stock_cero_en_vivo_es_agotado(indexed_store):
    meta = _top_product(indexed_store)
    live = LiveProduct(on_sale=True, price_eur=50.0, stock=0)
    tool = ProductSearchTool(indexed_store, FakeLiveClient({meta["product_id"]: live}))
    assert "agotado" in _line(tool.execute(query=QUERY), meta["name"])


def test_producto_que_la_api_da_por_retirado_sale_descatalogado(indexed_store):
    meta = _top_product(indexed_store)
    live = LiveProduct(on_sale=False)  # la API devolvió 404
    tool = ProductSearchTool(indexed_store, FakeLiveClient({meta["product_id"]: live}))
    assert "DESCATALOGADO" in _line(tool.execute(query=QUERY), meta["name"])


def test_si_la_api_falla_se_usa_el_seed(indexed_store):
    sin_cliente = ProductSearchTool(indexed_store).execute(query=QUERY)
    api_caida = ProductSearchTool(indexed_store, FakeLiveClient({})).execute(query=QUERY)
    assert api_caida == sin_cliente


def test_sin_product_id_no_se_consulta_la_api(indexed_store):
    client = FakeLiveClient({})
    tool = ProductSearchTool(indexed_store, client)
    assert tool._live_data([{"sku": "X"}]) == [None]
    assert client.asked == []