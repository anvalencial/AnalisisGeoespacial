"""Celdas compartidas por los tres notebooks de puntos."""
import nbformat as nbf

SETUP = r'''
import os, sys
# 1. ¿Qué Python usa este notebook? Debe terminar en ...\envs\geospatial\python.exe
print("Python:", sys.executable)

# 2. "Activar" el entorno: sin sus carpetas en el PATH, numpy y GDAL pueden fallar al importar.
#    Además se quita TauDEM, que trae su propia GDAL y rompe rasterio/pyogrio.
env = os.path.dirname(sys.executable)
carpetas_env = [env, os.path.join(env, "Library", "bin"), os.path.join(env, "Scripts")]
resto = [p for p in os.environ["PATH"].split(os.pathsep) if "taudem" not in p.lower()]
os.environ["PATH"] = os.pathsep.join(carpetas_env + resto)
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"] = os.path.join(env, "Library", "share", "proj")

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
                     "axes.labelsize": 10, "legend.fontsize": 8, "legend.framealpha": 0.9})
GDB = r"D:\Maestria\Avance2\Avance2.gdb"
FIG = Path(r"D:\Maestria\Avance2\figuras"); FIG.mkdir(exist_ok=True)
SALIDAS = Path(r"D:\Maestria\Avance2\salidas"); SALIDAS.mkdir(exist_ok=True)

# --- Estilo de mapas ---------------------------------
# Relieve sombreado gris de fondo, ríos azul claro, capas semitransparentes encima,
# coordenadas en grados-minutos-segundos en el marco, norte arriba a la izquierda,
# leyenda en caja blanca y escala abajo a la derecha.
import matplotlib.patheffects as pe
plt.rcParams.update({"font.family": "Verdana", "legend.fancybox": False, "legend.edgecolor": "0.75",
                     "legend.framealpha": 0.88, "axes.edgecolor": "#4a7ba6", "axes.linewidth": 1.0})
DEM_MAPA = r"D:\Maestria\Avance2\raster\dtm_200m.tif"
RIOS_MAPA = r"D:\Maestria\Avance2\raster\rios_mapa.gpkg"
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]      # contorno blanco para textos sobre el mapa
_cache = {}

def _sombreado():
    """Relieve sombreado (azimut 315°, altura 45°) del DEM de 200 m; se calcula una sola vez."""
    if "hs" not in _cache:
        import rasterio
        with rasterio.open(DEM_MAPA) as r:
            z = r.read(1, masked=True).astype(float).filled(np.nan); b = r.bounds; res = r.res[0]
        gy, gx = np.gradient(z * 2.0, res)                      # exageración vertical x2 para que se note el relieve
        pend = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
        az, alt = np.radians(315), np.radians(45)
        hs = np.sin(alt) * np.cos(pend) + np.cos(alt) * np.sin(pend) * np.cos(az - asp)
        _cache["hs"] = (np.clip(hs, 0, 1), (b.left, b.right, b.bottom, b.top))
    return _cache["hs"]

def mapa_base(ax, zona, alpha=1.0, margen=0.03, zoom=None, rios=True):
    """Encuadra el mapa en la zona y dibuja el relieve sombreado gris y los ríos principales."""
    x0, y0, x1, y1 = zona.total_bounds
    dx, dy = (x1 - x0) * margen, (y1 - y0) * margen
    ax.set_xlim(x0 - dx, x1 + dx); ax.set_ylim(y0 - dy, y1 + dy)
    try:
        hs, ext = _sombreado()
        ax.imshow(hs, extent=ext, cmap="gray", vmin=-0.45, vmax=1.0, alpha=alpha, zorder=0, interpolation="bilinear")
        if rios:
            if "rios" not in _cache:
                _cache["rios"] = gpd.read_file(RIOS_MAPA).to_crs(zona.crs)
            r = _cache["rios"]
            r.plot(ax=ax, color="#6f9fcf", lw=0.35 + (r["grid_code"] - 6) * 0.35, alpha=0.9, zorder=1)
    except Exception as e:
        print("Mapa sin relieve:", type(e).__name__, e)
    ax.set_xlim(x0 - dx, x1 + dx); ax.set_ylim(y0 - dy, y1 + dy)

def _dms(v, eje):
    """-76.5 -> 76°30'0"W"""
    h = ("W" if v < 0 else "E") if eje == "x" else ("S" if v < 0 else "N")
    v = abs(v); g = int(v); m = int(round((v - g) * 60))
    if m == 60: g, m = g + 1, 0
    return f"{g}°{m}'0\"{h}"

def coordenadas(ax, crs, paso=None):
    """Marcas de longitud y latitud (grados-minutos) en los cuatro lados del marco."""
    from pyproj import Transformer
    a_geo = Transformer.from_crs(crs, 4326, always_xy=True); a_xy = Transformer.from_crs(4326, crs, always_xy=True)
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    lon0, lat0 = a_geo.transform(x0, y0); lon1, lat1 = a_geo.transform(x1, y1)
    if paso is None:
        ancho = max(lon1 - lon0, lat1 - lat0)
        paso = 1.0 if ancho > 4 else 0.5 if ancho > 2 else 1 / 3 if ancho > 1 else 1 / 6
    ym, xm = (y0 + y1) / 2, (x0 + x1) / 2
    _, latm = a_geo.transform(xm, ym)
    lons = np.arange(np.ceil(lon0 / paso) * paso, lon1, paso)
    lats = np.arange(np.ceil(lat0 / paso) * paso, lat1, paso)
    xs = [a_xy.transform(l, latm)[0] for l in lons]
    lonm, _ = a_geo.transform(xm, ym)
    ys = [a_xy.transform(lonm, l)[1] for l in lats]
    ax.set_xticks(xs, [_dms(l, "x") for l in lons]); ax.set_yticks(ys, [_dms(l, "y") for l in lats])
    ax.tick_params(axis="both", which="both", direction="out", length=4, labelsize=6.5, color="0.3",
                   top=True, right=True, labeltop=True, labelright=True)
    plt.setp(ax.get_yticklabels(), rotation=90, va="center")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xlabel(""); ax.set_ylabel("")

def norte(ax, x=0.08, y=0.93, tam=0.07):
    """Flecha de norte mitad negra y mitad blanca, con la N encima (como en ArcGIS)."""
    from matplotlib.patches import Polygon
    w = tam * 0.35
    kw = dict(transform=ax.transAxes, zorder=12, lw=1, ec="k")
    ax.add_patch(Polygon([(x, y), (x - w, y - tam), (x, y - tam * 0.62)], fc="k", **kw))
    ax.add_patch(Polygon([(x, y), (x + w, y - tam), (x, y - tam * 0.62)], fc="w", **kw))
    ax.text(x, y + 0.012, "N", transform=ax.transAxes, ha="center", va="bottom", fontsize=13, zorder=12, path_effects=HALO)

def escala(ax, km=50):
    """Barra de escala blanca y negra en caja blanca, abajo a la derecha (coordenadas en metros)."""
    from matplotlib.patches import Rectangle
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    L = km * 1000; h = (y1 - y0) * 0.008
    xs = x1 - (x1 - x0) * 0.05 - L; ys = y0 + (y1 - y0) * 0.035
    ax.add_patch(Rectangle((xs - L * 0.12, ys - (y1 - y0) * 0.02), L * 1.38, (y1 - y0) * 0.055,
                           fc="white", ec="none", alpha=0.85, zorder=10))
    for i in range(4):
        ax.add_patch(Rectangle((xs + i * L / 4, ys), L / 4, h, fc="k" if i % 2 == 0 else "w", ec="k", lw=0.6, zorder=11))
    for v in (0, km / 2, km):
        ax.text(xs + v * 1000, ys + h * 1.6, f"{v:g}", ha="center", va="bottom", fontsize=6.5, zorder=11)
    ax.text(xs + L + L * 0.06, ys + h / 2, "km", ha="left", va="center", fontsize=6.5, zorder=11)

def norte_y_escala(ax, km=50):
    norte(ax); escala(ax, km)

def adornar(ax, titulo, letra=None, km=50, crs=None, coords=None):
    """Título, coordenadas en el marco, norte y escala.
    Las coordenadas se ponen solas cuando la figura tiene un solo mapa (en figuras de varios paneles estorban)."""
    ax.set_title((f"{letra}. " if letra else "") + titulo, loc="left")
    if crs is None and "zona" in globals():
        crs = globals()["zona"].crs
    if coords is None:
        paneles = [x for x in ax.figure.axes if x.get_label() != "<colorbar>"]
        coords = len(paneles) <= 1
    if coords and crs is not None:
        coordenadas(ax, crs)
    else:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    norte_y_escala(ax, km)

def rotulo(ax, x, y, texto, **kw):
    """Texto con halo blanco sobre el mapa (nombres de lugares, números de cuenca...)."""
    return ax.text(x, y, texto, path_effects=HALO, zorder=13, **{"fontsize": 8, "ha": "center", **kw})
'''

CARGA = r'''
# Mismos datos y misma limpieza de la parte 1
puntos = gpd.read_file(GDB, layer="MenM_puntos")
zona = gpd.read_file(GDB, layer="zona_estudio")
cuencas = gpd.read_file(GDB, layer="cuencas")
ventana = zona.union_all()
A = ventana.area                          # m²
duplicados = puntos.geometry.to_wkb().duplicated()
mm = puntos[puntos.within(ventana) & ~duplicados].copy().reset_index(drop=True)
xy = np.column_stack([mm.geometry.x, mm.geometry.y])
n = len(xy)
xmin, ymin, xmax, ymax = ventana.bounds
print(f"{n} eventos | ventana {A / 1e6:,.0f} km² | λ = {n / (A / 1e6):.3f} eventos/km²")
'''


def nuevo(md_titulo):
    nb = nbf.v4.new_notebook()
    C = []
    md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
    code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))
    md(md_titulo)
    return nb, C, md, code


def guardar(nb, C, ruta):
    nb["cells"] = C
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (geospatial)", "language": "python"}
    nbf.write(nb, ruta)
