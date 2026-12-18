import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Segundo Avance · Patrón de puntos (parte 1)
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

**Eventos:** inventario `MenM_2025_2026` (polígonos fotointerpretados, 2025–2026), convertidos a un punto interior por polígono.
**Ventana:** zona de estudio de la tesis (`zona_estudio`).
**Covariable de primer orden:** estar dentro o fuera de las 2 444 cuencas conectadas y torrenciales.

Capas cargadas con `scripts/01_cargar_capas.py` en `Avance2.gdb`.

En esta parte:
1. Cargar y revisar los datos
2. Explorar las marcas (año, zona de mapeo, área, llega al cauce)
3. Intensidad global y dentro/fuera de las cuencas
4. Centrografía

Después de cada resultado hay una celda **Mi interpretación** para que escribas qué significa.
""")

code(r"""
import os
# TauDEM trae su propia GDAL en el PATH y rompe rasterio/pyogrio: se quita antes de importar
os.environ["PATH"] = os.pathsep.join(p for p in os.environ["PATH"].split(os.pathsep) if "taudem" not in p.lower())

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Circle
from pointpats import centrography

plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 11, "font.size": 9})
GDB = r"D:\Maestria\Avance2\Avance2.gdb"
FIG = Path(r"D:\Maestria\Avance2\figuras"); FIG.mkdir(exist_ok=True)
""")

md(r"""
## 1. Cargar y revisar los datos
`gpd.read_file` lee cada capa de la geodatabase por su nombre (`layer`). Se revisa que todo esté en el mismo sistema de coordenadas (EPSG:32619, en metros), porque todas las distancias y áreas dependen de eso.
""")

code(r"""
puntos = gpd.read_file(GDB, layer="MenM_puntos")
poligonos = gpd.read_file(GDB, layer="MenM_poligonos")
zona = gpd.read_file(GDB, layer="zona_estudio")
cuencas = gpd.read_file(GDB, layer="cuencas")

for nombre, capa in [("puntos", puntos), ("polígonos", poligonos), ("zona", zona), ("cuencas", cuencas)]:
    print(f"{nombre:10s} {len(capa):>6} elementos   EPSG:{capa.crs.to_epsg()}")
""")

md(r"""
**Revisión de calidad.** Antes de cualquier análisis:
- ¿Hay puntos con exactamente las mismas coordenadas? Un duplicado da distancia 0 al vecino más cercano y distorsiona G, K y Clark–Evans.
- ¿Todos los puntos caen dentro de la ventana? Un punto afuera no tiene sentido en el análisis.
""")

code(r"""
ventana = zona.union_all()            # la ventana como un solo polígono de shapely
A_km2 = ventana.area / 1e6

duplicados = puntos.geometry.to_wkb().duplicated()
dentro = puntos.within(ventana)
print(f"Área de la ventana: {A_km2:,.0f} km²")
print(f"Puntos con coordenadas repetidas: {duplicados.sum()}")
print(f"Puntos fuera de la ventana: {(~dentro).sum()}")
""")

code(r"""
# Se dejan solo los puntos dentro de la ventana y sin repetir
mm = puntos[dentro & ~duplicados].copy().reset_index(drop=True)
n = len(mm)
print(f"Eventos para el análisis: {n}")
""")

md("**Mi interpretación:** _¿cuántos eventos se perdieron y por qué? ¿Es un problema para el análisis?_")

md(r"""
## 2. Las marcas de los eventos
Cada evento tiene atributos (marcas). Conocerlas sirve para decidir comparaciones: ¿hay diferencias por año o por zona de mapeo? Si una zona de mapeo tiene muchos más eventos por km² que las otras, puede ser susceptibilidad real o diferencias en cómo se mapeó (sesgo de detección).
""")

code(r"""
print("Eventos por año:")
print(mm["Anio"].value_counts(dropna=False).sort_index().to_string())
print("\nEventos por zona de mapeo:")
print(mm["Zona"].value_counts(dropna=False).sort_index().to_string())
print("\nEtiqueta preliminar 'llega al cauce' (Pre_etiq):")
print(mm["Pre_etiq"].value_counts(dropna=False).to_string())
""")

code(r"""
# Área de los polígonos (m²): la distribución es muy asimétrica, por eso se usa escala logarítmica
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.hist(np.log10(mm["Area_m2"].dropna()), bins=50, color="0.5")
ax.set_xlabel("log10(área del polígono, m²)"); ax.set_ylabel("Número de eventos")
ax.set_title("Tamaño de los movimientos en masa")
plt.tight_layout(); plt.savefig(FIG / "p01_areas.png", dpi=200, bbox_inches="tight")
print(mm["Area_m2"].describe(percentiles=[0.1, 0.5, 0.9]).round(0).to_string())
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 8))
zona.boundary.plot(ax=ax, color="k", lw=0.6)
cuencas.plot(ax=ax, color="#9FE1CB", lw=0)
mm.plot(ax=ax, markersize=0.3, color="#993C1D")
ax.set_title(f"{n:,} movimientos en masa (rojo) y cuencas seleccionadas (verde)")
ax.set_axis_off()
plt.savefig(FIG / "p02_mapa_eventos.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué patrón ves a simple vista? ¿Hay zonas sin eventos? ¿Coinciden los eventos con las cuencas seleccionadas?_")

md(r"""
## 3. Intensidad
**Intensidad global** (supone que es igual en toda la ventana): λ = n / área.

**Intensidad dentro y fuera de las cuencas seleccionadas:** si la selección de cuencas tiene sentido, la intensidad debería ser mayor adentro. La razón entre las dos dice cuántas veces más.
""")

code(r"""
lam = n / A_km2
print(f"Intensidad global: λ = {n} / {A_km2:,.0f} km² = {lam:.3f} eventos/km²")

union_cuencas = cuencas.union_all()
en_cuenca = mm.within(union_cuencas)
A_in = union_cuencas.intersection(ventana).area / 1e6
A_out = A_km2 - A_in
lam_in = en_cuenca.sum() / A_in
lam_out = (~en_cuenca).sum() / A_out

tabla = pd.DataFrame({
    "Eventos": [en_cuenca.sum(), (~en_cuenca).sum()],
    "Área (km²)": [A_in, A_out],
    "λ (eventos/km²)": [lam_in, lam_out],
}, index=["Dentro de las cuencas", "Fuera"]).round(3)
print(tabla.to_string())
print(f"\nRazón de intensidades (dentro / fuera): {lam_in / lam_out:.2f}")
""")

md("**Mi interpretación:** _¿la selección de cuencas concentra más movimientos? ¿Cuántas veces más? ¿Qué otra explicación podría haber?_")

md(r"""
## 4. Centrografía
- **Centro medio:** promedio de las coordenadas.
- **Distancia estándar:** cuánto se alejan, en promedio, los eventos del centro (círculo).
- **Elipse de desviación estándar:** si la dispersión tiene una dirección preferente.

Se calcula para todos los eventos y por grupo, para comparar. `centrography.ellipse` devuelve los dos semiejes (m) y el ángulo de rotación en radianes, medido desde el eje x en sentido antihorario.
""")

code(r"""
def centrografia(p):
    xy = np.column_stack([p.geometry.x, p.geometry.y])
    cx, cy = centrography.mean_center(xy)
    sd = centrography.std_distance(xy)
    sx, sy, theta = centrography.ellipse(xy)
    return dict(n=len(p), cx=cx, cy=cy, dist_std_km=sd / 1e3,
                semieje_mayor_km=max(sx, sy) / 1e3, semieje_menor_km=min(sx, sy) / 1e3,
                rotacion_grados=np.degrees(theta))

grupos = {"Todos": mm,
          "2025": mm[mm["Anio"] == 2025],
          "2026": mm[mm["Anio"] == 2026],
          "Probable Sí llega": mm[mm["Pre_etiq"] == "Probable Si"]}
centros = pd.DataFrame({k: centrografia(v) for k, v in grupos.items()}).T
centros.round(2)
""")

code(r"""
colores = {"Todos": "k", "2025": "#185FA5", "2026": "#BA7517", "Probable Sí llega": "#A32D2D"}
fig, ax = plt.subplots(figsize=(7, 8))
zona.boundary.plot(ax=ax, color="0.4", lw=0.6)
ax.scatter(mm.geometry.x, mm.geometry.y, s=0.2, c="0.8")
for nombre, r in centros.iterrows():
    c = colores[nombre]
    sx, sy, theta = centrography.ellipse(np.column_stack([grupos[nombre].geometry.x, grupos[nombre].geometry.y]))
    ax.add_patch(Ellipse((r.cx, r.cy), 2 * sx, 2 * sy, angle=np.degrees(theta), fill=False, color=c, lw=1.5, label=nombre))
    ax.add_patch(Circle((r.cx, r.cy), r.dist_std_km * 1e3, fill=False, color=c, ls="--", lw=0.8))
    ax.plot(r.cx, r.cy, "o", color=c, ms=5)
ax.legend(loc="lower left"); ax.set_axis_off()
ax.set_title("Centro medio, distancia estándar (--) y elipse por grupo")
plt.savefig(FIG / "p03_centrografia.png", dpi=200, bbox_inches="tight")
""")

md("""
**Mi interpretación:**
- _¿Hacia dónde se alarga la elipse? ¿Coincide con la orientación de las cordilleras?_
- _¿Cambió el centro entre 2025 y 2026? ¿Por qué podría ser (más lluvia en otra zona, otra zona de mapeo)?_
- _¿Los eventos que probablemente llegan al cauce están más concentrados que el resto?_
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (geospatial)", "language": "python"}
nbf.write(nb, sys.argv[1])
