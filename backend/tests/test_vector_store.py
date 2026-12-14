from models import Product
from vector_store import VectorStore


def make_product(**extra):
    base = dict(
        id="1",
        sku="FUR-TEST-001",
        name="Mesa Test",
        description="Mesa de prueba",
        category="Mesas",
        base_price=100,
        tax_rate=21,
        stock=1,
        status="ACTIVE",
    )
    return Product(**{**base, **extra})


def get_metadata(store, sku):
    return store.products.get(ids=[sku], include=["metadatas"])["metadatas"][0]


def test_measures_are_stored_in_metadata(tmp_path, fake_embedding):
    store = VectorStore(
        str(tmp_path / "chroma"), fake_embedding, 5, embedding_signature="fake"
    )
    store.add_products(
        [make_product(largo_cm=180, materiales=["madera", "metal"], colores=["blanco"])]
    )
    meta = get_metadata(store, "FUR-TEST-001")
    assert meta["largo_cm"] == 180
    assert meta["material_madera"] is True
    assert meta["material_metal"] is True
    assert meta["color_blanco"] is True
    # the measure can be used to filter
    found = store.products.get(where={"largo_cm": {"$lte": 200}})
    assert found["ids"] == ["FUR-TEST-001"]


def test_missing_measures_are_left_out(tmp_path, fake_embedding):
    store = VectorStore(
        str(tmp_path / "chroma"), fake_embedding, 5, embedding_signature="fake"
    )
    store.add_products([make_product()])  # no enrichment: must not fail
    meta = get_metadata(store, "FUR-TEST-001")
    assert "largo_cm" not in meta
    assert "material" not in meta
    assert meta["price_eur"] == 121.0


def test_material_and_colour_are_normalized_in_metadata(tmp_path, fake_embedding):
    store = VectorStore(
        str(tmp_path / "chroma"), fake_embedding, 5, embedding_signature="fake"
    )
    store.add_products(
        [make_product(materiales=["Plástico"], colores=["Blanco Roto"])]
    )
    meta = get_metadata(store, "FUR-TEST-001")
    meta["material_plastico"] is True
    meta["color_blanco roto"] is True
    # a normalized search value must find the product
    found = store.products.get(where={"material_plastico": True})
    assert found["ids"] == ["FUR-TEST-001"]


def test_max_distance_discards_unrelated_products(tmp_path, fake_embedding):
    products = [
        make_product(sku="FUR-A", name="Mesa roble", description="Mesa de comedor"),
        make_product(sku="FUR-B", name="Sofa gris", description="Sofa de tres plazas"),
    ]
    sin_umbral = VectorStore(
        str(tmp_path / "a"), fake_embedding, 5, embedding_signature="fake"
    )
    sin_umbral.add_products(products)
    # sin umbral devuelve los 2, aunque uno no tenga que ver
    assert len(sin_umbral.search_products("mesa").documents) == 2

    con_umbral = VectorStore(
        str(tmp_path / "b"), fake_embedding, 5, embedding_signature="fake",
        max_distance=0.5,
    )
    con_umbral.add_products(products)
    found = con_umbral.search_products("mesa")
    assert [m["sku"] for m in found.metadata] == ["FUR-A"]
    # una pregunta sin relacion no devuelve nada
    assert con_umbral.search_products("coche deportivo").is_empty()

def test_every_material_and_colour_can_be_searched(tmp_path, fake_embedding):
    store = VectorStore(
        str(tmp_path / "chroma"), fake_embedding, 5, embedding_signature="fake"
    )
    store.add_products(
        [
            make_product(
                sku="FUR-A",
                name="Sofá Lino",
                materiales=["Tela", "Lino"],
                colores=["Beige", "Crudo"],
            ),
            make_product(
                sku="FUR-B", name="Sofá Cuero", materiales=["Piel"], colores=["Negro"]
            ),
            make_product(sku="FUR-C", name="Sofá Sin Datos"),  # sin material ni color
        ]
    )

    def skus(**filters):
        found = store.search_products("sofá", **filters)
        return sorted(m["sku"] for m in found.metadata)

    # el segundo material cuenta igual que el primero, y mayúsculas y tildes dan igual
    assert skus(material="lino") == ["FUR-A"]
    assert skus(material="Tela") == ["FUR-A"]
    assert skus(color="crudo") == ["FUR-A"]
    assert skus(color="Beige") == ["FUR-A"]
    # los otros productos siguen encontrándose por lo suyo
    assert skus(material="piel") == ["FUR-B"]
    # un material que nadie tiene no devuelve nada
    assert skus(material="mármol") == []