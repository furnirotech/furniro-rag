from catalog import _parse_values, load_policy_chunks, load_products_from_seed


def test_seed_has_all_products(test_config):
    products = load_products_from_seed(test_config.SEED_PATH)
    assert len(products) == 80
    assert len({p.category for p in products}) == 6
    assert sum(not p.is_active for p in products) == 6


def test_price_includes_vat(test_config):
    products = {p.sku: p for p in load_products_from_seed(test_config.SEED_PATH)}
    nora = products["FUR-SIL-001"]
    assert nora.base_price == 100
    assert nora.price_with_vat == 121.0
    assert nora.category == "Sillas"


def test_parser_handles_escaped_quotes_and_null():
    rows = _parse_values("('a', 'it''s', 3, NULL, true), ('b', '', 2.5, 'x', false)")
    assert rows[0] == ["a", "it's", 3, None, True]
    assert rows[1] == ["b", "", 2.5, "x", False]


def test_policy_chunks_by_section(test_config):
    chunks = load_policy_chunks(test_config.POLICIES_PATH)
    sections = {c.section for c in chunks if c.source == "pedidos-y-envios.md"}
    assert "Coste del envío" in sections
    assert all(
    c.content.startswith(f"{c.title} — {c.section}\n")
    for c in chunks
    if c.section
)
