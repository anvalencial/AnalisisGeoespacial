# Mapas individuales de los datos y resultados, un mapa por archivo, con el mismo estilo
# (relieve gris, ríos, coordenadas en grados-minutos, norte, escala y leyenda en caja blanca).
#   python mapas_individuales.py   ->  figuras/mapas_individuales/{0_base,1_puntos,2_areas,3_superficies}/*.png
import sys, os, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)                                   # mapa_base, adornar, rotulo, estilo... (los mismos de los notebooks)

import warnings; warnings.filterwarnings("ignore")
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = FIG / "mapas_individuales"; OUT.mkdir(exist_ok=True)
zona = gpd.read_file(GDB, layer="zona_estudio")
CRS = zona.crs
cu = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg").to_crs(CRS)
cu["log_Vf"] = np.log(cu["Vf_mediana"])
ev = gpd.read_file(SALIDAS / "eventos_clusters.gpkg").to_crs(CRS)
mod = gpd.read_file(SALIDAS / "cuencas_modelos.gpkg").to_crs(CRS)
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]
FUENTE = "Fuente: inventario fotointerpretado 2025–2026; DEM ALOS 12.5 m; CHIRPS v3; Atlas Geológico de Colombia 2020"
hechos = []

def carpetas(nombre):
    """Subcarpeta según la parte del curso: base, puntos, áreas o superficies (la anomalía va en áreas y superficies)."""
    n = nombre[:2]
    if n == "01": return ["0_base"]
    if n in ("02", "03", "04", "05", "25", "28"): return ["1_puntos"]
    if n in ("26", "27", "29"): return ["3_superficies"]
    if n == "16": return ["2_areas", "3_superficies"]
    return ["2_areas"]

def lienzo():
    fig, ax = plt.subplots(figsize=(7.2, 8.6))
    mapa_base(ax, zona)
    zona.boundary.plot(ax=ax, color="0.15", lw=0.8, zorder=6)
    return fig, ax

def cerrar(fig, ax, nombre, titulo, fuente=FUENTE):
    adornar(ax, titulo, crs=CRS, coords=True)
    fig.text(0.02, 0.006, fuente, fontsize=5.8, color="0.35", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    for sub in carpetas(nombre):
        (OUT / sub).mkdir(exist_ok=True)
        fig.savefig(OUT / sub / f"{nombre}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig); hechos.append(nombre); print("ok", nombre)

def leyenda(ax, elementos, titulo, loc="lower left"):
    lg = ax.legend(handles=elementos, title=titulo, loc=loc, fontsize=6.5, title_fontsize=7, frameon=True)
    lg.set_zorder(20)

def coropleta(nombre, titulo, col, cmap, etiqueta, datos=None, k=5, fmt="{:.2f}", bins=None, invertir=False, cuantiles=False, abiertos=False):
    """Coropleta por cuenca con cortes naturales (como ArcGIS) o cortes dados."""
    import mapclassify as mc
    d = (cu if datos is None else datos).dropna(subset=[col])
    fig, ax = lienzo()
    clas = mc.UserDefined(d[col], bins) if bins is not None else (mc.Quantiles(d[col], k=k) if cuantiles else mc.NaturalBreaks(d[col], k=k))
    cm = (mcolors.LinearSegmentedColormap.from_list("c", cmap, N=len(clas.bins)) if isinstance(cmap, list) else plt.get_cmap(cmap, len(clas.bins)))
    colores = [cm(i) for i in range(len(clas.bins))]
    if invertir: colores = colores[::-1]
    d.assign(_c=clas.yb).plot(ax=ax, color=[colores[i] for i in clas.yb], ec="0.35", lw=0.08, alpha=0.92, zorder=3)
    lim = [d[col].min()] + list(clas.bins)
    def etq(i):
        a, b = fmt.format(lim[i]), fmt.format(lim[i + 1])
        if a == b: return a
        if abiertos and i == 0: return f"< {b}"
        if abiertos and i == len(clas.bins) - 1: return f"> {a}"
        return f"{a} – {b}"
    elem = [Patch(fc=colores[i], ec="0.4", lw=0.4, label=f"{etq(i)}  ({(clas.yb == i).sum()})") for i in range(len(clas.bins))]
    leyenda(ax, elem, etiqueta)
    cerrar(fig, ax, nombre, titulo)

# ---------------- 1. Datos base ----------------------------------------------------------------
fig, ax = lienzo()
cu.plot(ax=ax, fc="#e8a33d", ec="#8a5a12", lw=0.15, alpha=0.85, zorder=3)
leyenda(ax, [Patch(fc="#e8a33d", ec="#8a5a12", label=f"Cuencas conectadas y torrenciales ({len(cu):,})".replace(",", " ")),
             Line2D([], [], color="0.15", lw=0.8, label="Zona de estudio (70 737 km²)"),
             Line2D([], [], color="#6f9fcf", lw=1.2, label="Ríos principales")], "Zona de estudio")
cerrar(fig, ax, "01_zona_y_cuencas", "Zona de estudio y cuencas de orden 3")

fig, ax = lienzo()
cu.plot(ax=ax, fc="none", ec="#8a5a12", lw=0.15, alpha=0.6, zorder=3)
ev.plot(ax=ax, color="#b2182b", markersize=0.6, alpha=0.6, zorder=5)
leyenda(ax, [Line2D([], [], marker="o", ls="", color="#b2182b", ms=3, label=f"Movimientos en masa ({len(ev):,})".replace(",", " ")),
             Patch(fc="none", ec="#8a5a12", label="Cuencas conectadas y torrenciales")], "Inventario 2025–2026")
cerrar(fig, ax, "02_inventario_eventos", "Inventario de movimientos en masa 2025–2026")

for anio, color in [(2025, "#2166ac"), (2026, "#d6604d")]:
    fig, ax = lienzo()
    e = ev[ev["Anio"] == anio]
    e.plot(ax=ax, color=color, markersize=0.7, alpha=0.65, zorder=5)
    leyenda(ax, [Line2D([], [], marker="o", ls="", color=color, ms=3, label=f"Eventos {anio} ({len(e):,})".replace(",", " "))], f"Año {anio}")
    cerrar(fig, ax, f"0{3 if anio == 2025 else 4}_eventos_{anio}", f"Movimientos en masa de {anio}")

fig, ax = lienzo()
lleg = ev[ev["Pre_etiq"] == "Probable Si"]
ev.plot(ax=ax, color="0.55", markersize=0.4, alpha=0.35, zorder=4)
lleg.plot(ax=ax, color="#08519c", markersize=9, ec="white", lw=0.4, zorder=6)
leyenda(ax, [Line2D([], [], marker="o", ls="", color="#08519c", ms=5, label=f"Probable sí llega al cauce ({len(lleg)})"),
             Line2D([], [], marker="o", ls="", color="0.55", ms=3, label="Resto del inventario")], "Etiqueta preliminar")
cerrar(fig, ax, "05_eventos_llegan_al_cauce", "Eventos con etiqueta «llega al cauce»")

# ---------------- 2. Eventos por cuenca --------------------------------------------------------
coropleta("06_eventos_por_cuenca", "Número de eventos por cuenca", "n_mm", "YlOrRd", "Eventos por cuenca",
          bins=[0, 2, 5, 10, 25, cu.n_mm.max()], fmt="{:.0f}")
cu["tasa"] = cu["n_mm"] / cu["Area_km2"]
coropleta("07_densidad_eventos", "Densidad de eventos por cuenca", "tasa", "YlOrRd", "Eventos/km²",
          bins=[0, 0.25, 0.5, 1, 2, cu.tasa.max()])

# ---------------- 3. Variables explicativas por cuenca -----------------------------------------
V = [("08_indice_conectividad", "Porcentaje conectado (índice de conectividad)", "Pct_conect", "PuBu", "% del área conectada", "{:.0f}"),
     ("09_razon_ancho_alto_valle", "Razón ancho/alto del valle (Vf)", "Vf_mediana", "YlGn", "Vf (mediana)", "{:.2f}"),
     ("10_elevacion_media", "Elevación media por cuenca", "Z_media_m", "terrain", "Elevación (m s.n.m.)", "{:.0f}"),
     ("11_pendiente_media", "Pendiente media por cuenca", "Pend_media_grados", "OrRd", "Pendiente (°)", "{:.1f}"),
     ("12_integral_hipsometrica", "Integral hipsométrica", "Integral_Hipsometrica", "BuPu", "Integral hipsométrica", "{:.2f}"),
     ("13_densidad_drenaje", "Densidad de drenaje", "Densidad_Drenaje_Dd", "GnBu", "Dd (km/km²)", "{:.2f}"),
     ("14_curvatura_en_planta", "Curvatura en planta media", "Curv_Plano_media", "RdBu", "Curvatura en planta", "{:.3f}"),
     ("15_lluvia_media_anual", "Lluvia media anual (CHIRPS 1981–2025)", "Lluvia_media_anual_mm", "Blues", "Lluvia (mm/año)", "{:.0f}"),
     ("16_anomalia_lluvia", "Anomalía de lluvia ene-2025 a jun-2026", "Anomalia_lluvia_pct", "BrBG", "Anomalía (%)", "{:.1f}"),
     ("17_distancia_a_falla", "Distancia a la falla más cercana", "Dist_falla_km", "PuRd", "Distancia (km)", "{:.1f}"),
     ("18_densidad_vias", "Densidad de vías", "Dens_vias", "Greys", "Vías (km/km²)", "{:.2f}")]
HIPSO = ["#1a9850", "#a6d96a", "#fee08b", "#d8a868", "#8c5a2b"]
for nombre, titulo, col, cmap, etq, fmt in V:
    extra = {}
    if col == "Vf_mediana": extra = dict(cuantiles=True)
    if col == "Z_media_m": cmap = HIPSO
    if col == "Dens_vias": cmap, extra = "Purples", dict(bins=[0, 0.05, 0.2, 0.5, 1, cu.Dens_vias.max()])
    coropleta(nombre, titulo, col, cmap, etq, fmt=fmt, invertir=(col == "Dist_falla_km"), **extra)

fig, ax = lienzo()
GEO = {"Ignea": ("#e7298a", "Ígnea"), "Metamorfica": ("#7570b3", "Metamórfica"),
       "Sedimentaria": ("#e6ab02", "Sedimentaria"), "Volcanica": ("#d95f02", "Volcánica")}
g = cu["Geo_dominante"].astype(str)
for k, (c, _) in GEO.items():
    cu[g.str.contains(k[:5], case=False)].plot(ax=ax, color=c, ec="0.35", lw=0.08, alpha=0.92, zorder=3)
leyenda(ax, [Patch(fc=c, ec="0.4", label=f"{n} ({g.str.contains(k[:5], case=False).sum()})") for k, (c, n) in GEO.items()],
        "Litología dominante")
cerrar(fig, ax, "19_geologia_dominante", "Litología dominante por cuenca")

# ---------------- 4. Resultados -----------------------------------------------------------------
fig, ax = lienzo()
CL = {"HH": ("#d7191c", "Alto-alto"), "LL": ("#2c7bb6", "Bajo-bajo"), "HL": ("#fdae61", "Alto-bajo"),
      "LH": ("#abd9e9", "Bajo-alto"), "ns": ("#f0f0f0", "No significativo")}
lisa = mod["LISA_knn"].astype(str)
for k, (c, n) in CL.items():
    sel = lisa.str.upper().str.startswith(k.upper()) if k != "ns" else ~lisa.str.upper().str[:2].isin(["HH", "LL", "HL", "LH"])
    mod[sel].plot(ax=ax, color=c, ec="0.4", lw=0.08, alpha=0.95, zorder=3)
leyenda(ax, [Patch(fc=c, ec="0.4", label=f"{n} ({(lisa.str.upper().str.startswith(k.upper()) if k != 'ns' else ~lisa.str.upper().str[:2].isin(['HH','LL','HL','LH'])).sum()})")
             for k, (c, n) in CL.items()], "LISA (KNN-6, p < 0.05)")
cerrar(fig, ax, "20_lisa_tasa_eventos", "Agrupamientos LISA de la tasa de eventos")

coropleta("21_residuos_binomial_negativa", "Residuos de la binomial negativa", "res_nb", ["#4393c3", "#f7f7f7", "#f4a582", "#d6604d", "#b2182b"], "Residuo de Pearson",
          datos=mod, bins=[-0.5, 0.5, 1.5, 3, mod.res_nb.max()])
coropleta("22_prediccion_sdm", "Log tasa de eventos predicha por el SDM", "mejor_pred", "YlOrRd", "log((n+1)/área)", datos=mod)

car = pd.read_csv(SALIDAS / "car" / "car_efectos.csv")
datos = cu.dropna(subset=VARS).reset_index(drop=True)
if len(datos) == len(car):
    datos["phi_BYM"] = car["BYM"].values - car["BYM"].mean()     # centrado en cero (la media la absorbe el intercepto)
    lim = max(abs(datos.phi_BYM.min()), abs(datos.phi_BYM.max()))
    coropleta("23_efecto_espacial_bym", "Efecto espacial φ del modelo BYM", "phi_BYM", "PuOr_r", "φ centrado (log de la tasa)",
              datos=datos, bins=[-1, -0.5, -0.15, 0.15, 0.5, 1, lim], abiertos=True)
    p = pd.read_csv(SALIDAS / "validacion" / "pred_python.csv")
    b = pd.read_csv(SALIDAS / "validacion" / "pred_bym.csv.acum")
    datos["mu_bym_cv"] = np.nan; datos.loc[b.id.values - 1, "mu_bym_cv"] = b.mu_BYM.values
    datos["tasa_bym_cv"] = datos["mu_bym_cv"] / datos["Area_km2"]
    corte = datos["tasa_bym_cv"].quantile(0.8)
    fig, ax = lienzo()
    datos.plot(ax=ax, color="#fee8c8", ec="0.5", lw=0.06, alpha=0.9, zorder=3)
    datos[datos.tasa_bym_cv >= corte].plot(ax=ax, color="#b30000", ec="0.3", lw=0.08, zorder=4)
    top = datos.tasa_bym_cv >= corte
    leyenda(ax, [Patch(fc="#b30000", label=f"20 % prioritario ({top.sum()} cuencas, {100 * datos.n_mm[top].sum() / datos.n_mm.sum():.0f} % de los eventos)"),
                 Patch(fc="#fee8c8", ec="0.5", label="Resto de cuencas")], "Prioridad (BYM, validación cruzada)")
    cerrar(fig, ax, "24_cuencas_prioritarias_bym", "Cuencas prioritarias según el BYM (fuera de muestra)")
else:
    print("φ BYM: el número de cuencas no coincide; se omite")

malla = gpd.read_file(SALIDAS / "binomial_malla_prob.gpkg").to_crs(CRS)
colp = [c for c in malla.columns if c.lower().startswith("prob")][0]
fig, ax = lienzo()
malla.plot(ax=ax, column=colp, cmap="YlOrRd", alpha=0.85, zorder=3, legend=True,
           legend_kwds={"shrink": 0.45, "label": "Probabilidad relativa", "location": "right", "pad": 0.02})
cerrar(fig, ax, "25_probabilidad_logistica", "Probabilidad relativa de evento (regresión logística)")

sup = gpd.read_file(SALIDAS / "superficie_anomalia_kriging.gpkg").to_crs(CRS)
cols = [c for c in sup.columns if c != "geometry"]
cpred = [c for c in cols if "pred" in c.lower() or "anom" in c.lower()][0]
csd = [c for c in cols if "sd" in c.lower() or "desv" in c.lower() or "var" in c.lower()]
for nombre, titulo, col, cmap, etq in [("26_kriging_anomalia", "Anomalía de lluvia interpolada (kriging ordinario)", cpred, "BrBG", "Anomalía (%)")] + \
        ([("27_kriging_desviacion", "Desviación estándar del kriging", csd[0], "magma_r", "Desviación (%)")] if csd else []):
    fig, ax = lienzo()
    sup.plot(ax=ax, column=col, cmap=cmap, alpha=0.8, zorder=3, legend=True,
             legend_kwds={"shrink": 0.45, "label": etq, "location": "right", "pad": 0.02})
    cerrar(fig, ax, nombre, titulo)

fig, ax = lienzo()
h = ev[ev["hdbscan"] >= 0]
ev[ev["hdbscan"] < 0].plot(ax=ax, color="0.6", markersize=0.3, alpha=0.4, zorder=4)
h.plot(ax=ax, column="hdbscan", cmap="tab20", markersize=1.2, zorder=5)
leyenda(ax, [Line2D([], [], marker="o", ls="", color="#1f77b4", ms=3, label=f"En un foco ({h.hdbscan.nunique()} focos)"),
             Line2D([], [], marker="o", ls="", color="0.6", ms=3, label="Ruido (fuera de focos)")], "HDBSCAN")
cerrar(fig, ax, "28_focos_hdbscan", "Focos de movimientos en masa (HDBSCAN)")

est = gpd.read_file(r"D:\Maestria\Avance2\lluvia\ideam_estaciones.gpkg").to_crs(CRS)
est = est[est.within(zona.union_all())]
fig, ax = lienzo()
usar = set(pd.read_csv(SALIDAS / "ideam_vs_chirps.csv")["codigoestacion"].astype(int))
ok = est["codigoestacion"].astype(int).isin(usar)
est[~ok].plot(ax=ax, color="0.55", marker="^", markersize=22, ec="white", lw=0.5, zorder=6)
est[ok].plot(ax=ax, color="#08306b", marker="^", markersize=34, ec="white", lw=0.5, zorder=7)
leyenda(ax, [Line2D([], [], marker="^", ls="", color="#08306b", ms=6, label=f"Utilizables tras la depuración ({ok.sum()})"),
             Line2D([], [], marker="^", ls="", color="0.55", ms=5, label=f"Descartadas ({(~ok).sum()})")], "Estaciones automáticas IDEAM")
cerrar(fig, ax, "29_estaciones_ideam", "Estaciones automáticas del IDEAM en la zona", fuente="Fuente: IDEAM, datos.gov.co")

print(f"\n{len(hechos)} mapas en {OUT}")
