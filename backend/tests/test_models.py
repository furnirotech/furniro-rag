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

#Tests para añadir campos de datos enriquecidos al model Product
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


#Tests para incluir materiales, colores y medidas en el texto indexado
def test_documento_sin_datos_enriquecidos_no_cambia():
    """Sin datos nuevos, el texto es el de siempre."""
    p = Product(**BASE)
    assert p.to_document() == "Silla Nora. Categoría: Sillas. Silla de diseño."


def test_documento_incluye_materiales_colores_y_medidas():
    p = Product(
        **BASE,
        width_cm=45,
        depth_cm=52,
        height_cm=88,
        materials=["madera", "tela"],
        colors=["blanco"],
    )
    texto = p.to_document()
    assert "Materiales: madera, tela." in texto
    assert "Colores: blanco." in texto
    assert "Medidas: 45 cm de ancho, 52 cm de fondo, 88 cm de alto." in texto


def test_documento_con_medidas_parciales_y_peso():
    p = Product(**BASE, width_cm=45, weight_kg=4.5)
    texto = p.to_document()
    assert "Medidas: 45 cm de ancho." in texto
    assert "fondo" not in texto
    assert "Peso: 4,5 kg." in texto
    assert "None" not in texto

def test_texto_indexado_no_incluye_frases_de_stock():
    agotado = Product(**{**BASE, "description": "Taburete bajo de madera. Agotado."})
    assert agotado.to_document() == "Silla Nora. Categoría: Sillas. Taburete bajo de madera."
    descatalogado = Product(**{**BASE, "description": "Sofá gris. Ya no se vende."})
    assert "no se vende" not in descatalogado.to_document()