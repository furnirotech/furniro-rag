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
    assert meta["material"] == "madera"  # the first one is the main material
    assert meta["color"] == "blanco"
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
    assert meta["material"] == "plastico"
    assert meta["color"] == "blanco roto"
    # a normalized search value must find the product
    found = store.products.get(where={"material": "plastico"})
    assert found["ids"] == ["FUR-TEST-001"]