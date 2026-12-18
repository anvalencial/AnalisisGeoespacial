import sys
from comun_nb import SETUP, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Patrón de puntos (parte 1): visualización y centrografía
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

**Eventos:** inventario `MenM_2025_2026` (polígonos fotointerpretados, 2025–2026), convertidos a un punto interior por polígono.
**Ventana:** zona de estudio de la tesis (`zona_estudio`).
**Covariable de primer orden:** estar dentro o fuera de las 2 444 cuencas conectadas y torrenciales.

Capas cargadas con `scripts/01_cargar_capas.py` en `Avance2.gdb`. Sigue la estructura del notebook del curso `10_PointPatternAnalysis`:
1. Cargar y revisar los datos
2. Marcas de los eventos
3. Visualización: puntos, puntos en polígonos, hexágonos
4. Intensidad global y dentro/fuera de las cuencas
5. Centrografía: tendencia, dispersión y extensión

Después de cada resultado hay una celda **Mi interpretación** para que escribas qué significa.
""")

code(SETUP)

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

# Se dejan solo los puntos dentro de la ventana y sin repetir
mm = puntos[dentro & ~duplicados].copy().reset_index(drop=True)
n = len(mm)
xy = np.column_stack([mm.geometry.x, mm.geometry.y])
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

md(r"""
## 3. Visualización
Como en el notebook del curso, tres formas de ver el mismo patrón:
- **Puntos sobre el mapa:** muestra todo, pero con miles de puntos se tapan entre sí y no se ve dónde hay más.
- **Puntos en polígonos:** se cuentan los eventos en unidades que ya existen (tus cuencas). Es el paso al análisis de áreas.
- **Hexágonos (hex-binning):** una malla regular de hexágonos; cada uno se colorea por el número de eventos. Los hexágonos tienen el mismo tamaño y la misma forma, así que las comparaciones son justas.
""")

code(r"""
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

fig, ax = plt.subplots(figsize=(7, 8))
mapa_base(ax, zona)
cuencas.plot(ax=ax, color="#1D9E75", alpha=0.35, lw=0)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
mm.plot(ax=ax, markersize=0.6, color="#993C1D")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#993C1D", ms=4, label=f"Movimientos en masa ({n:,})"),
                   Patch(color="#1D9E75", alpha=0.35, label="Cuencas conectadas y torrenciales"),
                   Line2D([], [], color="k", lw=0.8, label="Zona de estudio")], loc="lower left")
adornar(ax, "Inventario de movimientos en masa 2025–2026")
plt.savefig(FIG / "p02_mapa_eventos.png", dpi=200, bbox_inches="tight")
""")

code(r"""
# Puntos en polígonos: cuántos eventos caen en cada cuenca (spatial join)
union = gpd.sjoin(mm[["geometry"]], cuencas[["ID_Salida", "geometry"]], predicate="within")
conteo = union.groupby("ID_Salida").size().rename("n_mm")
cuencas_c = cuencas.merge(conteo, on="ID_Salida", how="left")
cuencas_c["n_mm"] = cuencas_c["n_mm"].fillna(0).astype(int)
cuencas_c["dens_mm"] = cuencas_c["n_mm"] / cuencas_c["Area_km2"]
print(f"Cuencas sin eventos: {(cuencas_c.n_mm == 0).sum()} de {len(cuencas_c)}")
print(cuencas_c[["n_mm", "dens_mm"]].describe().round(2).to_string())

fig, ax = plt.subplots(figsize=(7, 8))
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
cuencas_c.plot(ax=ax, column="dens_mm", cmap="YlOrRd", scheme="NaturalBreaks", k=5, legend=True, lw=0,
               legend_kwds={"loc": "lower left", "title": "Eventos/km²", "fmt": "{:.1f}"})
adornar(ax, "Densidad de movimientos en masa por cuenca")
plt.savefig(FIG / "p03_densidad_cuencas.png", dpi=200, bbox_inches="tight")
""")

code(r"""
# Hexágonos: gridsize = número de hexágonos a lo ancho de la ventana (≈ 5 km de lado aquí)
fig, ax = plt.subplots(figsize=(7.6, 8))
mapa_base(ax, zona)
hb = ax.hexbin(xy[:, 0], xy[:, 1], gridsize=50, cmap="YlOrRd", mincnt=1, linewidths=0.2, edgecolors="0.6",
               alpha=0.85, bins="log")
zona.boundary.plot(ax=ax, color="k", lw=0.8)
plt.colorbar(hb, ax=ax, shrink=0.6, label="Eventos por hexágono (escala log)")
adornar(ax, "Eventos por hexágono (≈ 5 km de lado)")
plt.savefig(FIG / "p04_hexbin.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué ves en cada representación que no se veía en las otras? ¿Dónde están los focos?_")

md(r"""
## 4. Intensidad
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
## 5. Centrografía
Como en el curso, en tres grupos de medidas:
- **Tendencia:** centro medio (promedio de las coordenadas) y mediana euclidiana (el punto que minimiza la suma de distancias; menos sensible a eventos aislados).
- **Dispersión:** distancia estándar (círculo) y elipse de desviación estándar (dirección preferente).
- **Extensión:** la envolvente convexa, el rectángulo mínimo rotado y el círculo mínimo que contienen todos los eventos.

`centrography.ellipse` devuelve los dos semiejes (m) y el ángulo de rotación en radianes, medido desde el eje x en sentido antihorario.
""")

code(r"""
from pointpats import centrography
from matplotlib.patches import Ellipse, Circle

def centrografia(p):
    pts = np.column_stack([p.geometry.x, p.geometry.y])
    cx, cy = centrography.mean_center(pts)
    mx, my = centrography.euclidean_median(pts)
    sd = centrography.std_distance(pts)
    sx, sy, theta = centrography.ellipse(pts)
    return dict(n=len(p), cx=cx, cy=cy, mediana_x=mx, mediana_y=my,
                dist_centro_mediana_km=np.hypot(cx - mx, cy - my) / 1e3,
                dist_std_km=sd / 1e3, semieje_mayor_km=max(sx, sy) / 1e3,
                semieje_menor_km=min(sx, sy) / 1e3, rotacion_grados=np.degrees(theta))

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
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="0.3", lw=0.8)
ax.scatter(xy[:, 0], xy[:, 1], s=0.3, c="0.55", alpha=0.5)
for nombre, r in centros.iterrows():
    c = colores[nombre]
    g = grupos[nombre]
    sx, sy, theta = centrography.ellipse(np.column_stack([g.geometry.x, g.geometry.y]))
    ax.add_patch(Ellipse((r.cx, r.cy), 2 * sx, 2 * sy, angle=np.degrees(theta), fill=False, color=c, lw=1.5, label=nombre))
    ax.add_patch(Circle((r.cx, r.cy), r.dist_std_km * 1e3, fill=False, color=c, ls="--", lw=0.8))
    ax.plot(r.cx, r.cy, "o", color=c, ms=5)
    ax.plot(r.mediana_x, r.mediana_y, "x", color=c, ms=7)
ax.legend(loc="lower left", title="Elipse por grupo")
adornar(ax, "Centrografía: centro (●), mediana (×), dist. estándar (--)")
plt.savefig(FIG / "p05_centrografia.png", dpi=200, bbox_inches="tight")
""")

md("""
**Mi interpretación:**
- _¿Hacia dónde se alarga la elipse? ¿Coincide con la orientación de las cordilleras?_
- _¿El centro medio y la mediana están cerca? Si no, ¿qué te dice eso de los eventos aislados?_
- _¿Cambió el centro entre 2025 y 2026? ¿Por qué podría ser (más lluvia en otra zona, otra zona de mapeo)?_
""")

code(r"""
# Extensión: figuras que encierran todos los eventos
from shapely.geometry import Polygon, Point

hull = Polygon(centrography.hull(xy))
rect = Polygon(centrography.minimum_rotated_rectangle(xy))
(ccx, ccy), radio = centrography.minimum_bounding_circle(xy)
circulo = Point(ccx, ccy).buffer(radio)

ext = pd.DataFrame({"Área (km²)": [ventana.area, hull.area, rect.area, circulo.area]},
                   index=["Ventana (zona de estudio)", "Envolvente convexa", "Rectángulo mínimo rotado", "Círculo mínimo"]) / 1e6
print(ext.round(0).to_string())

fig, ax = plt.subplots(figsize=(7, 8))
gpd.GeoSeries([circulo], crs=zona.crs).boundary.plot(ax=ax, color="none")      # para que el encuadre incluya el círculo
mapa_base(ax, gpd.GeoDataFrame(geometry=[circulo], crs=zona.crs))
zona.boundary.plot(ax=ax, color="0.3", lw=0.8)
ax.scatter(xy[:, 0], xy[:, 1], s=0.3, c="0.55", alpha=0.5)
for geom, c, nombre in [(hull, "#185FA5", "Envolvente convexa"), (rect, "#BA7517", "Rectángulo mínimo rotado"), (circulo, "#A32D2D", "Círculo mínimo")]:
    gpd.GeoSeries([geom.boundary]).plot(ax=ax, color=c, lw=1.5, label=nombre)
ax.legend(loc="lower left")
adornar(ax, "Extensión de los eventos")
plt.savefig(FIG / "p06_extension.png", dpi=200, bbox_inches="tight")
""")

md("""
**Mi interpretación:** _compara el área de la envolvente convexa con la de la ventana. Si fueran muy distintas, ¿qué significaría usar la envolvente como ventana (como hacen algunos programas por defecto)?_
""")

guardar(nb, C, sys.argv[1])
