from catalog import apply_enrichment, load_enrichment
from models import Product

CABECERA = "id,sku,nombre,largo_cm,alto_cm,ancho_cm,plazas,materiales,colores,peso_kg,montaje\n"


def _producto(id):
    return Product(
        id=id, sku=f"SKU-{id}", name="Silla", description="d", category="Sillas",
        base_price=100, tax_rate=21, stock=1, status="ACTIVE",
    )


def _csv(tmp_path, filas, bom=True):
    ruta = tmp_path / "enriquecido.csv"
    ruta.write_text(CABECERA + filas, encoding="utf-8-sig" if bom else "utf-8")
    return str(ruta)


def test_lee_medidas_materiales_colores_y_montaje(tmp_path):
    ruta = _csv(
        tmp_path,
        '1,A,Silla Nora,50,85,45,,"{""pata"": ""Madera"", ""cuerpo"": ""Plástico""}",'
        '"{""asiento"": ""Blanco"", ""cuerpo"": ""Blanco""}",7,si\n',
    )
    ficha = load_enrichment(ruta)["1"]
    assert ficha["largo_cm"] == 50
    assert ficha["alto_cm"] == 85
    assert ficha["ancho_cm"] == 45
    assert ficha["peso_kg"] == 7
    assert ficha["materiales"] == ["Plástico", "Madera"]  # el cuerpo primero
    assert ficha["colores"] == ["Blanco"]  # sin repetidos
    assert ficha["montaje"] is True
    assert ficha["plazas"] is None


def test_la_primera_columna_se_lee_aunque_el_csv_lleve_bom(tmp_path):
    ruta = _csv(tmp_path, "1,A,Silla,50,85,45,,,,7,no\n", bom=True)
    assert "1" in load_enrichment(ruta)


def test_celdas_vacias_son_none_o_lista_vacia(tmp_path):
    ruta = _csv(tmp_path, "1,A,Conjunto,,,,,,,,\n")
    ficha = load_enrichment(ruta)["1"]
    assert ficha["largo_cm"] is None
    assert ficha["materiales"] == []
    assert ficha["montaje"] is None


def test_separa_valores_con_barra_y_plazas_enteras(tmp_path):
    ruta = _csv(tmp_path, '1,A,Sofa,215,85,95,3,"{""cuerpo"": ""Tela / Lino""}",,65,si\n')
    ficha = load_enrichment(ruta)["1"]
    assert ficha["materiales"] == ["Tela", "Lino"]
    assert ficha["plazas"] == 3


def test_json_roto_no_rompe_la_carga(tmp_path):
    ruta = _csv(tmp_path, "1,A,Silla,50,85,45,,{no es json,,7,si\n")
    assert load_enrichment(ruta)["1"]["materiales"] == []


def test_csv_que_no_existe_devuelve_vacio(tmp_path):
    assert load_enrichment(str(tmp_path / "no_existe.csv")) == {}


def test_apply_copia_los_datos_al_producto_con_ese_id():
    productos = [_producto("1"), _producto("2")]
    apply_enrichment(productos, {"1": {"largo_cm": 50.0, "materiales": ["Madera"], "montaje": True}})
    assert productos[0].largo_cm == 50
    assert productos[0].materiales == ["Madera"]
    assert productos[0].montaje is True


def test_apply_deja_igual_los_productos_sin_ficha():
    productos = [_producto("1"), _producto("2")]
    apply_enrichment(productos, {"1": {"largo_cm": 50.0}})
    assert productos[1].largo_cm is None
    assert productos[1].materiales == []


def test_apply_un_valor_vacio_no_pisa_lo_que_ya_habia():
    producto = _producto("1")
    producto.largo_cm = 99
    apply_enrichment([producto], {"1": {"largo_cm": None, "materiales": []}})
    assert producto.largo_cm == 99


def test_apply_ignora_ids_que_no_estan_en_el_catalogo():
    productos = [_producto("1")]
    apply_enrichment(productos, {"999": {"largo_cm": 10.0}})
    assert productos[0].largo_cm is None