"""Loading of the knowledge sources: FullStack's catalog and our policies.

- Catalog: parsed from FullStack's `database/seed.sql` (a snapshot).
  TODO (students): read it from their API instead (GET /api/v1/products and
  GET /api/v1/products/:id) so the index stays up to date.
- Policies: markdown files in data/politicas/, split by `## ` sections.
"""

import re
from pathlib import Path
from typing import Any, Dict, List

from models import PolicyChunk, Product

# ---------------------------------------------------------------- seed.sql ---

_INSERT_RE = re.compile(
    r"INSERT INTO\s+(\w+)\s*\(([^)]*)\)\s*VALUES\s*(.*?);\s*$",
    re.IGNORECASE | re.DOTALL | re.MULTILINE,
)


def _parse_values(values_sql: str) -> List[List[Any]]:
    """Split `(a, 'b', 3), (...)` into rows of Python values.

    Handles quoted strings with '' escapes, numbers, NULL, true/false and
    `--` comments between rows. Enough for FullStack's seed; not a full SQL parser.
    """
    rows: List[List[Any]] = []
    row: List[Any] = []
    token = ""
    in_string = False
    was_string = False
    depth = 0
    i = 0
    n = len(values_sql)

    def flush():
        nonlocal token, was_string
        raw = token.strip()
        if was_string:
            row.append(token)
        elif raw.upper() == "NULL" or raw == "":
            row.append(None)
        elif raw.lower() in ("true", "false"):
            row.append(raw.lower() == "true")
        else:
            try:
                row.append(float(raw) if "." in raw else int(raw))
            except ValueError:
                row.append(raw)
        token = ""
        was_string = False

    while i < n:
        ch = values_sql[i]
        if in_string:
            if ch == "'":
                if i + 1 < n and values_sql[i + 1] == "'":
                    token += "'"
                    i += 1
                else:
                    in_string = False
            else:
                token += ch
        elif ch == "-" and values_sql.startswith("--", i) and depth == 0:
            # comment until end of line
            while i < n and values_sql[i] != "\n":
                i += 1
        elif ch == "'":
            in_string = True
            was_string = True
            token = ""
        elif ch == "(":
            depth += 1
            if depth == 1:
                row = []
                token = ""
            else:
                token += ch
        elif ch == ")":
            depth -= 1
            if depth == 0:
                flush()
                rows.append(row)
            else:
                token += ch
        elif ch == "," and depth == 1:
            flush()
        elif depth >= 1 and not was_string:
            token += ch
        i += 1
    return rows


def parse_seed_tables(sql: str) -> Dict[str, List[Dict[str, Any]]]:
    """Return {table: [row dict, ...]} for every INSERT in the seed."""
    tables: Dict[str, List[Dict[str, Any]]] = {}
    for match in _INSERT_RE.finditer(sql):
        table = match.group(1)
        columns = [c.strip() for c in match.group(2).split(",")]
        for values in _parse_values(match.group(3)):
            tables.setdefault(table, []).append(dict(zip(columns, values)))
    return tables


def load_products_from_seed(seed_path: str) -> List[Product]:
    """Read FullStack's seed.sql and return its products with their category name."""
    sql = Path(seed_path).read_text(encoding="utf-8")
    tables = parse_seed_tables(sql)
    categories = {c["id"]: c["name"] for c in tables.get("categories", [])}
    products = []
    for row in tables.get("products", []):
        products.append(
            Product(
                id=str(row["id"]),
                sku=str(row["sku"]),
                name=str(row["name"]),
                description=str(row.get("description") or ""),
                category=str(categories.get(row["category_id"], "Sin categoría")),
                base_price=float(row["base_price"]),
                tax_rate=float(row.get("tax_rate") or 21),
                stock=int(row.get("stock") or 0),
                status=str(row.get("status") or "ACTIVE"),
            )
        )
    return products


# ---------------------------------------------------------------- policies ---


def _split_long(text: str, size: int) -> List[str]:
    """Split a section that is too long by paragraphs, keeping them whole."""
    if len(text) <= size:
        return [text]
    parts, current = [], ""
    for paragraph in text.split("\n\n"):
        if current and len(current) + len(paragraph) + 2 > size:
            parts.append(current.strip())
            current = ""
        current += paragraph + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


def load_policy_chunks(policies_path: str, chunk_size: int = 800) -> List[PolicyChunk]:
    """Read every .md in the folder and split it by `## ` sections.

    Each chunk starts with the document title and the section heading, so it
    still makes sense on its own when retrieved.
    TODO (students): compare this with other chunking strategies.
    """
    chunks: List[PolicyChunk] = []
    folder = Path(policies_path)
    if not folder.exists():
        return chunks
    for path in sorted(folder.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        text = path.read_text(encoding="utf-8")
        title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else path.stem
        sections = re.split(r"^##\s+", text, flags=re.MULTILINE)
        index = 0
        for section in sections[1:]:
            heading, _, body = section.partition("\n")
            for part in _split_long(body.strip(), chunk_size):
                chunks.append(
                    PolicyChunk(
                        content=f"{title} — {heading.strip()}\n{part}",
                        source=path.name,
                        title=title,
                        section=heading.strip(),
                        chunk_index=index,
                    )
                )
                index += 1
        if len(sections) == 1 and text.strip():  # document without ## sections
            for part in _split_long(text.strip(), chunk_size):
                chunks.append(
                    PolicyChunk(
                        content=part, source=path.name, title=title, chunk_index=index
                    )
                )
                index += 1
    return chunks
