import httpx

from fullstack_client import FullStackClient

BASE_URL = "https://api.ejemplo.test"


def _cliente(handler) -> FullStackClient:
    """Cliente cuyas llamadas las responde `handler`, sin tocar internet."""
    http = httpx.Client(transport=httpx.MockTransport(handler))
    return FullStackClient(BASE_URL, client=http)


def test_producto_a_la_venta_devuelve_precio_con_iva_y_stock():
    def handler(request):
        assert request.url.path == "/api/v1/products/abc"
        return httpx.Response(200, json={"basePrice": 100, "taxRate": 21, "stock": 3})

    live = _cliente(handler).get_product("abc")
    assert live.on_sale is True
    assert live.price_eur == 121.0
    assert live.stock == 3


def test_404_significa_descatalogado():
    live = _cliente(lambda request: httpx.Response(404)).get_product("abc")
    assert live.on_sale is False
    assert live.price_eur is None


def test_error_del_servidor_devuelve_none():
    assert _cliente(lambda request: httpx.Response(500)).get_product("abc") is None


def test_api_caida_devuelve_none():
    def handler(request):
        raise httpx.ConnectError("sin conexión")

    assert _cliente(handler).get_product("abc") is None


def test_respuesta_inesperada_devuelve_none():
    def handler(request):
        return httpx.Response(200, json={"algo": "raro"})

    assert _cliente(handler).get_product("abc") is None