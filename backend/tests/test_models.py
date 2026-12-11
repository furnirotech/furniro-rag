from models import Product

# Un producto "de siempre", como los que salen de seed.sql
BASE = dict(
    id="1",
    sku="FUR-SIL-001",
    name="Silla Nora",
    description="Silla de diseño.",
    category="Sillas",
    base_price=100,
    tax_rate=21,
    stock=5,
    status="ACTIVE",
)


def test_producto_sin_datos_enriquecidos():
    """Un producto sin fila en el CSV sigue siendo válido."""
    p = Product(**BASE)
    assert p.width_cm is None
    assert p.depth_cm is None
    assert p.height_cm is None
    assert p.weight_kg is None
    assert p.materials == []
    assert p.colors == []


def test_producto_con_datos_enriquecidos():
    p = Product(
        **BASE,
        width_cm=45,
        depth_cm=52,
        height_cm=88,
        materials=["madera", "tela"],
        colors=["blanco"],
        weight_kg=4.5,
    )
    assert p.width_cm == 45
    assert p.height_cm == 88
    assert p.materials[0] == "madera"  # el primero es el principal
    assert p.colors == ["blanco"]
    assert p.weight_kg == 4.5


def test_los_datos_de_siempre_no_cambian():
    """Los campos nuevos no deben alterar el precio con IVA."""
    p = Product(**BASE, width_cm=45)
    assert p.price_with_vat == 121.0