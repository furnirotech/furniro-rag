import unicodedata

def normalize(text: str) -> str:
    """'Roble Macizo ' -> 'roble macizo' (minúsculas, sin tildes, sin espacios al borde)."""
    decomposed = unicodedata.normalize("NFD", text.strip().lower())
    return "".join(c for c in decomposed if unicodedata.category(c) != "Mn")