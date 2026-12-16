"""Generate presentation-ready PNGs (tables + charts) from the final benchmark.

Usage (from the repo root, on the eval branch):

    uv run --with matplotlib python eval/graficas_presentacion.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "benchmark_cliente" / "resumen_por_tema.csv"
OUT_DIR = ROOT / "benchmark_cliente" / "graficas"

COLOR_V0 = "#9aa5b1"
COLOR_V3 = "#2563eb"
TEXT_COLOR = "#1f2937"

GLOBAL_ROWS = [
    ("Respuestas con texto", "v0_con_texto", "v3_con_texto", "/80"),
    ("Respuestas vacías", "v0_vacias", "v3_vacias", ""),
    ("Errores técnicos", "v0_errores", "v3_errores", ""),
    ("Latencia mediana (s)", "v0_latencia_mediana_s", "v3_latencia_mediana_s", ""),
    ("Adecuadas según el juez", "v0_adecuadas_juez", "v3_adecuadas_juez", "/16"),
]

SHORT_LABELS = {
    "Buscar un producto": "Buscar producto",
    "Medidas y espacio": "Medidas",
    "Materiales, colores y uso": "Materiales/colores",
    "Presupuesto, disponibilidad y compra": "Presupuesto/compra",
    "Envío, entrega y montaje": "Envío/montaje",
    "Devoluciones, cancelaciones y cambios": "Devoluciones",
    "Garantía, incidencias y atención al cliente": "Garantía/soporte",
    "Privacidad, límites y preguntas poco concretas": "Privacidad/límites",
}


def read_rows():
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["tema"]]
    topics = [r for r in rows if r["tema"] != "Total"]
    total = next(r for r in rows if r["tema"] == "Total")
    return topics, total


def style_axes(ax):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=TEXT_COLOR)


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ {path.relative_to(ROOT.parent)}")


def chart_global_table(topics, total):
    """Slide-ready summary table: V0 vs V3 on the global metrics."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.axis("off")
    headers = ["Métrica", "V0 · Inicial", "V3 · Final"]
    cells = []
    for label, v0_key, v3_key, suffix in GLOBAL_ROWS:
        v0, v3 = total[v0_key], total[v3_key]
        if "latencia" in label:
            cells.append([label, f"{float(v0):.2f} s", f"{float(v3):.2f} s"])
        else:
            cells.append([label, f"{v0}{suffix}", f"{v3}{suffix}"])
    table = ax.table(
        cellText=cells,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.46, 0.27, 0.27],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 2.0)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d1d5db")
        if row == 0:
            cell.set_facecolor("#1e3a8a")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#f8fafc" if row % 2 else "white")
            if col > 0:
                cell.set_text_props(fontweight="bold")
            if col == 2 and cells[row - 1][1] != cells[row - 1][2]:
                cell.set_text_props(color=COLOR_V3, fontweight="bold")
    ax.set_title(
        "Furniro · Chatbot inicial (V0) vs entrega final (V3) · 80 preguntas",
        fontsize=14, fontweight="bold", color=TEXT_COLOR, pad=20,
    )
    save(fig, "tabla_global.png")


def chart_text_per_topic(topics):
    """Grouped horizontal bars: answers with text per topic, V0 vs V3."""
    order = sorted(
        topics, key=lambda r: int(r["v3_con_texto"]) - int(r["v0_con_texto"])
    )
    labels = [SHORT_LABELS.get(r["tema"], r["tema"]) for r in order]
    v0 = np.array([int(r["v0_con_texto"]) for r in order])
    v3 = np.array([int(r["v3_con_texto"]) for r in order])
    y = np.arange(len(order))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(y - height / 2, v0, height, label="V0 · Inicial", color=COLOR_V0)
    ax.barh(y + height / 2, v3, height, label="V3 · Final", color=COLOR_V3)
    for yi, (a, b) in enumerate(zip(v0, v3)):
        ax.text(a + 0.15, yi - height / 2, str(a), va="center", fontsize=10,
                color=TEXT_COLOR)
        ax.text(b + 0.15, yi + height / 2, str(b), va="center", fontsize=10,
                fontweight="bold", color=COLOR_V3)
    ax.set_yticks(y, labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, 11.2)
    ax.set_xticks(range(0, 11))
    ax.set_xlabel("Consultas con respuesta (de 10)", fontsize=11)
    ax.axvline(10, color="#d1d5db", linewidth=0.8, linestyle="--")
    ax.set_title(
        "Respuestas con texto por tema", fontsize=14, fontweight="bold",
        color=TEXT_COLOR, pad=12,
    )
    ax.legend(loc="lower right", frameon=False, fontsize=11)
    ax.grid(axis="x", color="#eef1f4", zorder=0)
    ax.set_axisbelow(True)
    style_axes(ax)
    save(fig, "con_texto_por_tema.png")


def chart_judge_per_topic(topics, total):
    """Grouped bars: judge-adequate answers per topic (sample of 2 per topic)."""
    labels = [SHORT_LABELS.get(r["tema"], r["tema"]) for r in topics]
    v0 = [int(r["v0_adecuadas_juez"]) for r in topics]
    v3 = [int(r["v3_adecuadas_juez"]) for r in topics]
    x = np.arange(len(topics))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - width / 2, v0, width, label="V0 · Inicial", color=COLOR_V0)
    ax.bar(x + width / 2, v3, width, label="V3 · Final", color=COLOR_V3)
    for xi, (a, b) in enumerate(zip(v0, v3)):
        ax.text(xi - width / 2, a + 0.05, str(a), ha="center", fontsize=10)
        ax.text(xi + width / 2, b + 0.05, str(b), ha="center", fontsize=10,
                fontweight="bold", color=COLOR_V3)
    ax.set_xticks(x, labels, fontsize=10, rotation=20, ha="right")
    ax.set_ylim(0, 2.5)
    ax.set_yticks([0, 1, 2])
    ax.set_ylabel("Adecuadas (muestra: 2 por tema)", fontsize=11)
    ax.set_title(
        "Calidad según el juez LLM · Total muestra: V0 7/16 → V3 9/16",
        fontsize=14, fontweight="bold", color=TEXT_COLOR, pad=12,
    )
    ax.legend(frameon=False, fontsize=11)
    ax.grid(axis="y", color="#eef1f4", zorder=0)
    ax.set_axisbelow(True)
    style_axes(ax)
    save(fig, "adecuadas_juez_por_tema.png")


def chart_delta(topics):
    """Diverging bars: change in answers with text (V3 - V0), sorted."""
    deltas = [
        (SHORT_LABELS.get(r["tema"], r["tema"]),
         int(r["v3_con_texto"]) - int(r["v0_con_texto"]))
        for r in topics
    ]
    deltas.sort(key=lambda item: item[1])
    labels = [d[0] for d in deltas]
    values = [d[1] for d in deltas]
    colors = ["#dc2626" if v < 0 else ("#9aa5b1" if v == 0 else "#16a34a")
              for v in values]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    bars = ax.barh(labels, values, color=colors, height=0.6)
    for bar, value in zip(bars, values):
        offset = 0.08 if value >= 0 else -0.08
        ax.text(value + offset, bar.get_y() + bar.get_height() / 2,
                f"{value:+d}" if value else "0",
                va="center", ha="left" if value >= 0 else "right",
                fontsize=11, fontweight="bold", color=TEXT_COLOR)
    ax.axvline(0, color=TEXT_COLOR, linewidth=0.8)
    ax.set_xlim(-2.6, 7)
    ax.set_xlabel("Cambio en respuestas con texto (V3 − V0, de 10)", fontsize=11)
    ax.set_title(
        "Dónde mejoró el chatbot: Devoluciones y Garantía pasan a 10/10",
        fontsize=14, fontweight="bold", color=TEXT_COLOR, pad=12,
    )
    ax.grid(axis="x", color="#eef1f4", zorder=0)
    ax.set_axisbelow(True)
    style_axes(ax)
    save(fig, "delta_por_tema.png")


def main():
    topics, total = read_rows()
    print(f"Leyendo {CSV_PATH.relative_to(ROOT.parent)} "
          f"({len(topics)} temas + total)")
    chart_global_table(topics, total)
    chart_text_per_topic(topics)
    chart_judge_per_topic(topics, total)
    chart_delta(topics)
    print(f"Listo: {len(list(OUT_DIR.glob('*.png')))} imágenes en "
          f"eval/benchmark_cliente/graficas/")


if __name__ == "__main__":
    main()