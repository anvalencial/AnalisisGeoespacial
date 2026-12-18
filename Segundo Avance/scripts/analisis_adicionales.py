# Cuatro análisis adicionales del segundo avance:
#   x01 clustering jerárquico de los eventos (dendrograma + mapa, comparado con K-means)
#   x02 puntos marcados: ¿los eventos que "llegan al cauce" se agrupan más que el resto? (L con etiquetado al azar)
#   x03 DBSCAN con una marca (lluvia media de la cuenca) además de x, y
#   x04 random forest frente a OLS en las cuencas (misma respuesta y variables que el modelo de áreas)
# Es exploratorio: usa el estilo y la limpieza del notebook 03.   python analisis_adicionales.py
import json, time
from pathlib import Path

NB = Path(r"D:\Maestria\Avance2\03_puntos_parte3.ipynb")
celdas = json.load(open(NB, encoding="utf-8"))["cells"]
for i in (1, 2):                                   # estilo de mapas + carga y limpieza de los eventos (mm, xy, zona)
    exec("".join(celdas[i]["source"]))

from scipy.spatial import cKDTree
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster, set_link_color_palette
from sklearn.cluster import AgglomerativeClustering, KMeans, DBSCAN
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import adjusted_rand_score
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import statsmodels.api as sm

OKABE = ["#0072B2", "#E69F00", "#56B4E9", "#CC79A7", "#5E3C99", "#D55E00", "#8C510A"]
set_link_color_palette(OKABE[:5])                 # dendrograma sin rojo ni verde
rng = np.random.default_rng(42)
SAL = Path(r"D:\Maestria\Avance2\salidas")

# ======================= x01 · Clustering jerárquico =======================
t = time.time()
K = 5
conect = kneighbors_graph(xy, 10, include_self=False)              # solo une eventos vecinos: así escala a 12 969
mm["ward"] = AgglomerativeClustering(n_clusters=K, linkage="ward", connectivity=conect).fit_predict(xy)
mm["km5"] = KMeans(K, n_init=10, random_state=0).fit_predict(xy)
ari = adjusted_rand_score(mm.km5, mm.ward)
muestra = rng.choice(len(xy), 1500, replace=False)                 # el dendrograma completo es ilegible: muestra de 1 500
Z = linkage(xy[muestra] / 1000, method="ward")
print(f"x01 jerárquico: ARI con K-means = {ari:.2f} | {time.time() - t:.0f} s")

fig, ax = plt.subplots(1, 3, figsize=(21, 7.5), gridspec_kw={"width_ratios": [1.15, 1, 1]}, layout="constrained")
corte = Z[-K + 1, 2] * 0.98
dendrogram(Z, ax=ax[0], no_labels=True, color_threshold=corte, above_threshold_color="0.6",
           link_color_func=None)
ax[0].axhline(corte, color="k", ls="--", lw=1); ax[0].text(5, corte * 1.03, f"corte en {K} grupos", fontsize=9)
ax[0].set_ylabel("Distancia de Ward (km)"); ax[0].set_title("A. Dendrograma (muestra de 1 500 eventos)", loc="left")
ax[0].spines[["top", "right"]].set_visible(False)
for a, col, tit, letra in [(ax[1], "ward", "Jerárquico (Ward)", "B"), (ax[2], "km5", f"K-means (k = {K})", "C")]:
    mapa_base(a, zona)
    zona.boundary.plot(ax=a, color="k", lw=0.8, zorder=5)
    orden = mm.geometry.x.groupby(mm[col]).mean().sort_values().index          # colores de oeste a este
    cmap = {g: OKABE[i] for i, g in enumerate(orden)}
    mm.plot(ax=a, color=[cmap[g] for g in mm[col]], markersize=0.6, zorder=4)
    adornar(a, tit, letra)
fig.suptitle(f"Clustering jerárquico frente a K-means: casi la misma partición (índice de Rand ajustado = {ari:.2f})",
             fontsize=14, fontweight="bold")
plt.savefig(FIG / "x01_jerarquico.png", dpi=200, bbox_inches="tight"); plt.close()

# ======================= x02 · Puntos marcados (llega al cauce) =======================
t = time.time()
marca = (mm["Pre_etiq"] == "Probable Si").values
d = np.arange(250, 20001, 250)
arbol = cKDTree(xy)
pares = np.array([arbol.query_ball_point(xy, r, return_length=True) - 1 for r in d]).T   # vecinos de cada evento a cada d

def L_de(sel):
    """L(d) de los eventos 'sel' contados frente a todos los eventos (K cruzada sin corrección de borde)."""
    lam = n / A
    K_ = pares[sel].mean(axis=0) / lam
    return np.sqrt(K_ / np.pi) - d

L_obs = L_de(marca)
sims = np.array([L_de(rng.permutation(marca)) for _ in range(199)])     # etiquetado al azar: misma ubicación, marca barajada
lo, hi = np.percentile(sims, [2.5, 97.5], axis=0)
fuera = d[(L_obs > hi)]
print(f"x02 marcados: {marca.sum()} con marca | por encima de la envolvente en {len(fuera)} de {len(d)} distancias | {time.time() - t:.0f} s")

fig, ax = plt.subplots(1, 2, figsize=(16, 7.5), gridspec_kw={"width_ratios": [1, 1.25]}, layout="constrained")
mapa_base(ax[0], zona)
zona.boundary.plot(ax=ax[0], color="k", lw=0.8, zorder=5)
mm[~marca].plot(ax=ax[0], color="0.55", markersize=0.3, alpha=0.5, zorder=3)
mm[marca].plot(ax=ax[0], color=OKABE[5], markersize=9, edgecolor="k", linewidth=0.3, zorder=4)
ax[0].legend(handles=[Line2D([], [], marker="o", ls="", color=OKABE[5], mec="k", ms=6, label=f"Llega al cauce, preliminar ({marca.sum()})"),
                      Line2D([], [], marker="o", ls="", color="0.55", ms=4, label=f"Resto ({(~marca).sum():,})".replace(",", " "))],
             loc="lower left", fontsize=8)
adornar(ax[0], "Marca: ¿el evento llega al cauce?", "A")
ax[1].fill_between(d / 1000, lo, hi, color="0.85", label="Envolvente: marca barajada al azar (199)")
ax[1].plot(d / 1000, L_obs, color=OKABE[5], lw=2.2, label="Eventos que llegan al cauce")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("Distancia d (km)"); ax[1].set_ylabel("L(d) − d  (m)")
ax[1].set_title("B. ¿Se agrupan más que el resto de los eventos?", loc="left")
ax[1].legend(loc="upper left", fontsize=9); ax[1].spines[["top", "right"]].set_visible(False)
fig.suptitle("Puntos marcados: L cruzada con etiquetado al azar", fontsize=14, fontweight="bold")
plt.savefig(FIG / "x02_marcados_cauce.png", dpi=200, bbox_inches="tight"); plt.close()

# ======================= x03 · DBSCAN con marca (lluvia) =======================
t = time.time()
cu = gpd.read_file(SAL / "cuencas_tabla.gpkg")[["Lluvia_media_anual_mm", "geometry"]].to_crs(zona.crs)
en = gpd.sjoin(mm[["geometry"]], cu, predicate="within", how="inner")
en = en[~en.index.duplicated()].dropna(subset=["Lluvia_media_anual_mm"])
X2 = np.column_stack([en.geometry.x, en.geometry.y]) / 1500                    # 1 unidad = 1.5 km (el eps usado)
LL = 150.0                                                                     # 1 unidad = 150 mm de lluvia media anual
X3 = np.column_stack([X2, en["Lluvia_media_anual_mm"].values / LL])
en["solo_xy"] = DBSCAN(eps=1, min_samples=20).fit_predict(X2)
en["xy_lluvia"] = DBSCAN(eps=1, min_samples=20).fit_predict(X3)
res = {c: (en[c].max() + 1, (en[c] == -1).mean()) for c in ["solo_xy", "xy_lluvia"]}
print(f"x03 DBSCAN: {len(en)} eventos en cuencas | solo x,y: {res['solo_xy'][0]} grupos, {res['solo_xy'][1]:.0%} ruido | "
      f"x,y + lluvia: {res['xy_lluvia'][0]} grupos, {res['xy_lluvia'][1]:.0%} ruido | {time.time() - t:.0f} s")

fig, ax = plt.subplots(1, 2, figsize=(16, 8.5), layout="constrained")
for a, col, tit, letra in [(ax[0], "solo_xy", "Solo ubicación (x, y)", "A"),
                           (ax[1], "xy_lluvia", "Ubicación + lluvia media (x, y, lluvia)", "B")]:
    mapa_base(a, zona)
    zona.boundary.plot(ax=a, color="k", lw=0.8, zorder=5)
    en[en[col] == -1].plot(ax=a, color="0.6", markersize=0.3, alpha=0.4, zorder=3)
    g = en[en[col] >= 0]
    orden = g.geometry.x.groupby(g[col]).mean().sort_values().index
    cmap = {k: OKABE[i % len(OKABE)] for i, k in enumerate(orden)}
    g.plot(ax=a, color=[cmap[k] for k in g[col]], markersize=3, edgecolor="k", linewidth=0.1, zorder=4)
    adornar(a, f"{tit}: {res[col][0]} grupos, {res[col][1]:.0%} ruido", letra)
fig.suptitle("DBSCAN con una marca: eps = 1.5 km en el espacio y 150 mm en la lluvia (eventos dentro de las cuencas)",
             fontsize=14, fontweight="bold")
plt.savefig(FIG / "x03_dbscan_lluvia.png", dpi=200, bbox_inches="tight"); plt.close()

# ======================= x04 · Random forest frente a OLS =======================
t = time.time()
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
tabla = gpd.read_file(SAL / "cuencas_tabla.gpkg")
tabla["log_Vf"] = np.log(tabla["Vf_mediana"])
tabla["log_tasa"] = np.log((tabla["n_mm"] + 1) / tabla["Area_km2"])
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica"]
NOM = {"Pct_conect": "% conectado (IC)", "log_Vf": "log Vf", "Z_media_m": "Elevación", "Integral_Hipsometrica": "Int. hipsométrica",
       "Densidad_Drenaje_Dd": "Dens. drenaje", "Curv_Plano_media": "Curv. en planta", "Lluvia_media_anual_mm": "Lluvia media",
       "Anomalia_lluvia_pct": "Anomalía lluvia", "Dist_falla_km": "Dist. a falla", "Dens_vias": "Dens. vías",
       "Geo_Ignea": "Ígnea", "Geo_Metamorfica": "Metamórfica"}
dat = tabla.dropna(subset=VARS).reset_index(drop=True)
X, y = dat[VARS].astype(float).values, dat["log_tasa"].values
c = dat.geometry.representative_point()
bloque = (np.floor(c.x / 20000).astype(int) * 1000 + np.floor(c.y / 20000).astype(int)).values   # bloques de 20 km
ub = np.unique(bloque); rng.shuffle(ub); part = {b: i % 10 for i, b in enumerate(ub)}
fold = np.array([part[b] for b in bloque])

def r2(o, p): return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)
pred = {"OLS": np.zeros_like(y), "Random forest": np.zeros_like(y)}
pred_in = {}
for k in range(10):
    e, p = fold != k, fold == k
    pred["OLS"][p] = sm.OLS(y[e], sm.add_constant(X[e])).fit().predict(sm.add_constant(X[p], has_constant="add"))
    rf = RandomForestRegressor(500, min_samples_leaf=5, n_jobs=-1, random_state=0).fit(X[e], y[e])
    pred["Random forest"][p] = rf.predict(X[p])
rf_all = RandomForestRegressor(500, min_samples_leaf=5, n_jobs=-1, random_state=0, oob_score=True).fit(X, y)
r2_ajuste = r2(y, rf_all.predict(X))
cv = {m: r2(y, p_) for m, p_ in pred.items()}
imp = permutation_importance(rf_all, X, y, n_repeats=10, random_state=0, n_jobs=-1)
im = pd.Series(imp.importances_mean, index=[NOM[v] for v in VARS]).sort_values()
print(f"x04 RF: R² ajuste {r2_ajuste:.2f} | OOB {rf_all.oob_score_:.2f} | R² bloques: OLS {cv['OLS']:.2f}, RF {cv['Random forest']:.2f} | {time.time() - t:.0f} s")
print(im.sort_values(ascending=False).round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.3]}, layout="constrained")
barras = {"RF, datos de ajuste": r2_ajuste, "RF, fuera de bolsa": rf_all.oob_score_,
          "RF, bloques de 20 km": cv["Random forest"], "OLS, bloques de 20 km": cv["OLS"]}
cols = [OKABE[3], OKABE[3], OKABE[4], OKABE[0]]
ax[0].barh(list(barras)[::-1], list(barras.values())[::-1], color=cols[::-1])
for i, v in enumerate(list(barras.values())[::-1]):
    ax[0].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=10, fontweight="bold")
ax[0].set_xlabel("R² del log de la tasa"); ax[0].set_xlim(0, max(barras.values()) * 1.2)
ax[0].set_title("A. El bosque aprende el ruido: R² alto al ajustar, bajo fuera de muestra", loc="left", fontsize=11)
ax[0].spines[["top", "right"]].set_visible(False)
ax[1].barh(im.index, im.values, color=OKABE[0])
ax[1].set_xlabel("Importancia por permutación (pérdida de R² al barajar la variable)")
ax[1].set_title("B. Qué variables usa el bosque", loc="left", fontsize=11)
ax[1].spines[["top", "right"]].set_visible(False)
fig.suptitle("Random forest en las cuencas: misma respuesta (log tasa) y mismas 12 variables que el modelo de áreas",
             fontsize=13, fontweight="bold")
plt.savefig(FIG / "x04_random_forest.png", dpi=200, bbox_inches="tight"); plt.close()
print("Listo")
