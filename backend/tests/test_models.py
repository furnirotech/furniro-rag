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
    assert p.largo_cm is None
    assert p.ancho_cm is None
    assert p.alto_cm is None
    assert p.peso_kg is None
    assert p.materiales == []
    assert p.colores == []


def test_producto_con_datos_enriquecidos():
    p = Product(
        **BASE,
        largo_cm=45,
        ancho_cm=52,
        alto_cm=88,
        materiales=["madera", "tela"],
        colores=["blanco"],
        peso_kg=4.5,
    )
    assert p.largo_cm == 45
    assert p.alto_cm == 88
    assert p.materiales[0] == "madera"  # el primero es el principal
    assert p.colores == ["blanco"]
    assert p.peso_kg == 4.5


def test_los_datos_de_siempre_no_cambian():
    """Los campos nuevos no deben alterar el precio con IVA."""
    p = Product(**BASE, largo_cm=45)
    assert p.price_with_vat == 121.0


#Tests para incluir materiales, colores y medidas en el texto indexado
def test_documento_sin_datos_enriquecidos_no_cambia():
    """Sin datos nuevos, el texto es el de siempre."""
    p = Product(**BASE)
    assert p.to_document() == "Silla Nora. Categoría: Sillas. Silla de diseño."


def test_documento_incluye_materiales_colores_y_medidas():
    p = Product(
        **BASE,
        largo_cm=45,
        ancho_cm=52,
        alto_cm=88,
        materiales=["madera", "tela"],
        colores=["blanco"],
    )
    texto = p.to_document()
    assert "Materiales: madera, tela." in texto
    assert "Colores: blanco." in texto
    assert "Medidas: 45 cm de largo, 52 cm de ancho (profundidad), 88 cm de alto." in texto


def test_documento_con_medidas_parciales_y_peso():
    p = Product(**BASE, largo_cm=45, peso_kg=4.5)
    texto = p.to_document()
    assert "Medidas: 45 cm de largo." in texto
    assert "profundidad" not in texto
    assert "Peso: 4,5 kg." in texto
    assert "None" not in texto

def test_texto_indexado_no_incluye_frases_de_stock():
    agotado = Product(**{**BASE, "description": "Taburete bajo de madera. Agotado."})
    assert agotado.to_document() == "Silla Nora. Categoría: Sillas. Taburete bajo de madera."
    descatalogado = Product(**{**BASE, "description": "Sofá gris. Ya no se vende."})
    assert "no se vende" not in descatalogado.to_document()

def test_producto_con_montaje_y_plazas():
    p = Product(**BASE, montaje=True, plazas=3)
    assert p.montaje is True
    assert p.plazas == 3


def test_producto_sin_montaje_ni_plazas():
    p = Product(**BASE)
    assert p.montaje is None
    assert p.plazas is None