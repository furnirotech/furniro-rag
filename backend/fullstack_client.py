"""Cliente de la API pública de FullStack: precio y stock en vivo.

Si la API no responde, `get_product` devuelve None y quien la llama usa
el dato del seed, para que el chat no se caiga si la tienda está caída.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class LiveProduct:
    on_sale: bool  # False = ya no se vende (la API devuelve 404)
    price_eur: Optional[float] = None  # con IVA
    stock: Optional[int] = None


class FullStackClient:
    def __init__(self, base_url: str, timeout: float = 3.0, client=None):
        self.base_url = base_url.rstrip("/")
        self.client = client or httpx.Client(timeout=timeout)

    def get_product(self, product_id: str) -> Optional[LiveProduct]:
        """Datos en vivo de un producto, o None si no se ha podido consultar."""
        try:
            response = self.client.get(f"{self.base_url}/api/v1/products/{product_id}")
        except httpx.HTTPError as e:
            logger.warning("FullStack no responde (%s): se usa el seed", e)
            return None
        if response.status_code == 404:
            return LiveProduct(on_sale=False)
        if response.status_code != 200:
            logger.warning("FullStack devolvió %s: se usa el seed", response.status_code)
            return None
        try:
            data = response.json()
            price = round(data["basePrice"] * (1 + data["taxRate"] / 100), 2)
            return LiveProduct(on_sale=True, price_eur=price, stock=int(data["stock"]))
        except (ValueError, KeyError, TypeError) as e:
            logger.warning("Respuesta de FullStack inesperada (%s): se usa el seed", e)
            return None