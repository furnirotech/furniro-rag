"""Revisión a mano de los colores de color_clip_probe.py, desde el navegador.

Paso 1 (preparar):
  uv run python scripts/revision_colores.py
  -> procesado/revision_colores.html
     Una tarjeta por hueco (recorte + foto original) con un desplegable YA RELLENO
     con la sugerencia de CLIP. Los dudosos salen primero y en naranja.

Paso 2: abre el HTML en el navegador, cambia SOLO los desplegables que estén mal
  y pulsa "Descargar CSV". Se descarga revision_colores.csv (en Descargas).
  Lo que vas eligiendo se guarda solo en el navegador: si cierras y vuelves, sigue ahí.

Paso 3 (aplicar):
  uv run python scripts/revision_colores.py --aplicar
  -> procesado/correcciones_manuales.csv  (sku, variable=colores.cuerpo, valor)
     Busca revision_colores.csv en procesado/ y, si no está, el más nuevo de Descargas.
     O dile dónde está:  --aplicar --csv "C:/Users/HP/Downloads/revision_colores.csv"
     Si correcciones_manuales.csv ya existe, se conservan sus otras filas (los materiales).
"""

import argparse
import html
import json
import os
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent  # .../data
PROCESADO = DATA_DIR / "procesado"
IMAGENES = DATA_DIR / "imagenes"

PROBE = PROCESADO / "colores_probe.csv"
RECORTES = PROCESADO / "recortes.csv"
HTML = PROCESADO / "revision_colores.html"
NOMBRE_CSV = "revision_colores.csv"
CORRECCIONES = PROCESADO / "correcciones_manuales.csv"
VARIABLE = "colores.cuerpo"
SIN_COLOR = "(no sé / sin color)"

COLORES = [
    "Blanco", "Beige / Crudo", "Gris", "Negro", "Madera natural", "Marrón", "Azul", "Verde",
    "Terracota / Mostaza", "Rosa", "Rojo", "Dorado", "Cobre", "Transparente", "Multicolor",
]
# Muestra de color para el desplegable (solo visual)
MUESTRA = {
    "Blanco": "#f4f4f2", "Beige / Crudo": "#e1d4bc", "Gris": "#9a9a9a", "Negro": "#222",
    "Madera natural": "#cda573", "Marrón": "#734e34", "Azul": "#2d55a0", "Verde": "#3c7d4b",
    "Terracota / Mostaza": "#d28c3c", "Rosa": "#e8afb9", "Rojo": "#b41e28", "Dorado": "#c8a550",
    "Cobre": "#b96e46", "Transparente": "#dff3ff", "Multicolor": "linear-gradient(90deg,#e33,#fc3,#3c6,#36f)",
}


def resolver_ruta(ruta) -> Path | None:
    if not isinstance(ruta, str) or not ruta:
        return None
    p = Path(ruta)
    for c in (p, DATA_DIR / p, IMAGENES / "recortes" / Path(ruta.replace("\\", "/")).name):
        if c.exists():
            return c
    return None


def buscar_original(recorte: Path | None) -> Path | None:
    if recorte is None:
        return None
    return next((IMAGENES / "originales").glob(f"{recorte.stem}.*"), None)


def preparar(umbral: float):
    df = pd.read_csv(PROBE)
    rec = pd.read_csv(RECORTES).drop_duplicates("sku")[["sku", "ruta_recorte"]]
    h = df[df["tipo"] == "hueco"].merge(rec, on="sku", how="left")
    h["recorte"] = h["ruta_recorte"].map(resolver_ruta)
    h["original"] = h["recorte"].map(buscar_original)
    h["dudoso"] = (h["prob"] < umbral) | (h["prob_sin_reglas"] < umbral)
    h = h.sort_values(["dudoso", "prob"], ascending=[False, True])

    def img(p):
        if not p:
            return "<div class='no'>sin imagen</div>"
        rel = Path(os.path.relpath(p, HTML.parent)).as_posix()
        return f"<a href='{html.escape(rel)}' target='_blank'><img src='{html.escape(rel)}'></a>"

    def desplegable(sku, sugerido):
        ops = "".join(
            f"<option{' selected' if c == sugerido else ''}>{html.escape(c)}</option>"
            for c in COLORES + [SIN_COLOR]
        )
        return f"<select data-sku='{html.escape(sku)}' data-sug='{html.escape(sugerido)}'>{ops}</select>"

    tarjetas = "".join(
        f"<div class='t{' d' if r.dudoso else ''}' data-nombre='{html.escape(r.nombre)}'>"
        f"{img(r.recorte)}{img(r.original)}"
        f"<b>{html.escape(r.sku)}</b> {html.escape(r.nombre)}<br>"
        f"<small>material: {html.escape(str(r.material) if pd.notna(r.material) else '-')} · "
        f"CLIP: {r.color_pred} ({r.prob:.2f}), 2º {html.escape(r.color_pred_2)}</small><br>"
        f"<span class='m'></span>{desplegable(r.sku, r.color_pred)}</div>"
        for r in h.itertuples()
    )
    muestras = json.dumps(MUESTRA, ensure_ascii=False)
    HTML.write_text(f"""<!DOCTYPE html><meta charset='utf-8'><title>Revisión de colores</title>
<style>
body{{font-family:sans-serif;margin:20px}}
.t{{display:inline-block;width:340px;margin:8px;padding:8px;border:2px solid #ccc;border-radius:8px;vertical-align:top}}
.t.d{{border-color:#f0a030;background:#fff8ec}}
.t.cambiado{{border-color:#2a8;background:#efffef}}
img{{width:160px;height:160px;object-fit:contain;background:#eee;margin-right:4px}}
.no{{display:inline-block;width:160px;height:160px;background:#eee;color:#888}}
select{{font-size:16px;margin-top:6px;padding:3px}}
.m{{display:inline-block;width:22px;height:22px;border:1px solid #888;border-radius:4px;vertical-align:middle;margin-right:6px}}
#barra{{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ddd;z-index:1}}
button{{font-size:16px;padding:6px 14px}}
</style>
<div id='barra'><b>Colores a revisar: {len(h)}</b> ({int(h['dudoso'].sum())} dudosos en naranja, primero).
Cambia solo los que estén mal y pulsa
<button onclick='descargar()'>Descargar CSV</button> <span id='cuenta'></span>
<button onclick='reiniciar()' style='float:right;font-size:12px'>Volver a las sugerencias</button></div>
{tarjetas}
<script>
const MUESTRA = {muestras};
const CLAVE = 'revision_colores';
const guardado = JSON.parse(localStorage.getItem(CLAVE) || '{{}}');
const sels = [...document.querySelectorAll('select')];
function pintar(s) {{
  s.parentElement.querySelector('.m').style.background = MUESTRA[s.value] || '#fff';
  s.parentElement.classList.toggle('cambiado', s.value !== s.dataset.sug);
  document.getElementById('cuenta').textContent =
    sels.filter(x => x.value !== x.dataset.sug).length + ' cambiados';
}}
sels.forEach(s => {{
  if (guardado[s.dataset.sku]) s.value = guardado[s.dataset.sku];
  s.addEventListener('change', () => {{
    guardado[s.dataset.sku] = s.value; localStorage.setItem(CLAVE, JSON.stringify(guardado)); pintar(s);
  }});
  pintar(s);
}});
function reiniciar() {{
  if (!window.confirm('¿Borrar tus cambios y volver a las sugerencias?')) return;
  localStorage.removeItem(CLAVE); location.reload();
}}
function descargar() {{
  const q = v => '"' + String(v).replace(/"/g, '""') + '"';
  const filas = [['sku','nombre','sugerencia','color'].join(',')].concat(sels.map(s =>
    [s.dataset.sku, s.parentElement.dataset.nombre, s.dataset.sug, s.value].map(q).join(',')));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(['\\ufeff' + filas.join('\\n')], {{type: 'text/csv'}}));
  a.download = '{NOMBRE_CSV}'; a.click();
}}
</script>""", encoding="utf-8")
    print(f"{len(h)} huecos ({int(h['dudoso'].sum())} dudosos: prob < {umbral}).")
    print(f"Abre en el navegador:\n  {HTML}")


def buscar_csv(ruta: Path | None) -> Path:
    if ruta:
        return ruta
    if (PROCESADO / NOMBRE_CSV).exists():
        return PROCESADO / NOMBRE_CSV
    # el navegador puede llamarlo revision_colores (1).csv si ya había uno
    candidatos = sorted((Path.home() / "Downloads").glob("revision_colores*.csv"),
                        key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidatos:
        raise SystemExit(f"No encuentro {NOMBRE_CSV} ni en procesado/ ni en Descargas. Usa --csv RUTA")
    return candidatos[0]


def aplicar(ruta: Path | None):
    ruta = buscar_csv(ruta)
    print(f"Leo {ruta}")
    rev = pd.read_csv(ruta, encoding="utf-8-sig", dtype=str).fillna("")
    malos = rev[~rev["color"].isin(COLORES + [SIN_COLOR])]
    if len(malos):
        raise SystemExit("Colores que no entiendo (no he guardado nada):\n" + malos.to_string(index=False))
    ok = rev[rev["color"] != SIN_COLOR]
    nuevas = pd.DataFrame({"sku": ok["sku"], "variable": VARIABLE, "valor": ok["color"]})
    if CORRECCIONES.exists():
        viejas = pd.read_csv(CORRECCIONES, encoding="utf-8-sig")
        clave = set(zip(nuevas.sku, nuevas.variable))
        viejas = viejas[[(s, v) not in clave for s, v in zip(viejas.sku, viejas.variable)]]
        nuevas = pd.concat([viejas, nuevas], ignore_index=True)
    nuevas.to_csv(CORRECCIONES, index=False, encoding="utf-8")
    cambiados = (rev["color"] != rev["sugerencia"]).sum()
    print(f"Guardado {CORRECCIONES}: {len(ok)} colores ({cambiados} cambiados a mano).")
    sin = rev.loc[rev["color"] == SIN_COLOR, "sku"]
    if len(sin):
        print(f"Sin color (los marcaste como 'no sé'): {', '.join(sin)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--aplicar", action="store_true", help="pasa la revisión a correcciones_manuales.csv")
    p.add_argument("--csv", type=Path, help="ruta del CSV descargado (si no, lo busca)")
    p.add_argument("--umbral", type=float, default=0.5, help="por debajo de esta prob. se marca como dudoso")
    a = p.parse_args()
    aplicar(a.csv) if a.aplicar else preparar(a.umbral)


if __name__ == "__main__":
    main()
