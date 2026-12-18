import sys
from comun_nb import SETUP, CARGA, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Patrón de puntos (parte 3): focos y heterogeneidad
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

1. **DBSCAN:** focos densos con forma libre; los eventos aislados quedan como ruido.
2. **HDBSCAN:** versión jerárquica de DBSCAN, encuentra focos de densidad variable.
3. **K-means:** divide los eventos en k regiones (de `11_Clustering`).
4. **K no homogénea:** ¿el agrupamiento que mostró la parte 2 se explica solo porque la intensidad cambia de un lugar a otro, o queda agrupamiento adicional?

Corresponde a *Identifying clusters* de `10_PointPatternAnalysis` y a `11_Clustering`. La K no homogénea es un paso más, para separar heterogeneidad (primer orden) de interacción (segundo orden).
""")

code(SETUP)
code(CARGA)

md(r"""
## 1. DBSCAN
Un evento es **núcleo** si tiene al menos `min_samples` eventos a menos de `eps` metros. Los núcleos conectados forman un grupo; los eventos que no alcanzan ningún grupo son **ruido** (etiqueta −1).

**Cómo elegir `eps`:** se ordena, para todos los eventos, la distancia a su vecino número `min_samples`. La curva sube lento y después se dispara: el punto donde cambia (el "codo") es un buen `eps`. Mira la gráfica y ajusta `EPS` si te parece otro valor.
""")

code(r"""
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans
from sklearn.metrics import silhouette_score

MIN_SAMPLES = 20
dk = np.sort(cKDTree(xy).query(xy, k=MIN_SAMPLES + 1)[0][:, -1])
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(dk); ax.set_yscale("log")
ax.set_xlabel("Eventos ordenados"); ax.set_ylabel(f"Distancia al vecino {MIN_SAMPLES} (m)")
for pct in [50, 75, 90]:
    ax.axhline(np.percentile(dk, pct), ls=":", c="0.5"); ax.text(10, np.percentile(dk, pct), f"P{pct} = {np.percentile(dk, pct):.0f} m", fontsize=8)
ax.set_title("Gráfico de distancias k para elegir eps")
plt.tight_layout(); plt.savefig(FIG / "p11_k_distancias.png", dpi=200, bbox_inches="tight")
""")

code(r"""
EPS = 1500   # m: ajústalo según el codo de la gráfica anterior
mm["dbscan"] = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit_predict(xy)
n_grupos = mm["dbscan"].max() + 1
print(f"DBSCAN (eps = {EPS} m, min_samples = {MIN_SAMPLES}): {n_grupos} grupos, "
      f"{(mm['dbscan'] == -1).mean():.0%} de los eventos como ruido")
print(mm.loc[mm["dbscan"] >= 0, "dbscan"].value_counts().head(10).to_string())
""")

md("**Mi interpretación:** _¿cuántos focos hay y qué tan grandes son? ¿Qué pasa si subes o bajas `EPS`?_")

md(r"""
## 2. HDBSCAN
No necesita `eps`: prueba todas las densidades y se queda con los grupos más estables. Solo se elige el tamaño mínimo de un grupo (`min_cluster_size`). Por eso funciona mejor cuando hay focos muy densos y otros más dispersos.
""")

code(r"""
mm["hdbscan"] = HDBSCAN(min_cluster_size=50, min_samples=10).fit_predict(xy)
n_hdb = mm["hdbscan"].max() + 1
print(f"HDBSCAN: {n_hdb} focos, {(mm['hdbscan'] == -1).mean():.0%} de los eventos como ruido")

from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

# Recuadro de acercamiento: 60 × 60 km alrededor del foco DBSCAN más grande
foco = mm[mm["dbscan"] == mm.loc[mm["dbscan"] >= 0, "dbscan"].value_counts().idxmax()]
cx_, cy_ = foco.geometry.x.mean(), foco.geometry.y.mean()
R = 30_000
recuadro = (cx_ - R, cy_ - R, cx_ + R, cy_ + R)
colores_grupo = plt.get_cmap("tab20")

def pintar_grupos(a, col, tam_ruido, tam_grupo):
    mm[mm[col] == -1].plot(ax=a, color="0.55", markersize=tam_ruido, alpha=0.4)
    grupos = mm[mm[col] >= 0]
    grupos.plot(ax=a, color=[colores_grupo(g % 20) for g in grupos[col]], markersize=tam_grupo,
                edgecolor="k", linewidth=0.1)

fig, ax = plt.subplots(1, 3, figsize=(19, 7.5), gridspec_kw={"width_ratios": [1, 1, 1]})
for a, col, tit, letra in [(ax[0], "dbscan", f"DBSCAN: {n_grupos} grupos ({(mm.dbscan == -1).mean():.0%} ruido)", "A"),
                           (ax[1], "hdbscan", f"HDBSCAN: {n_hdb} focos ({(mm.hdbscan == -1).mean():.0%} ruido)", "B")]:
    mapa_base(a, zona)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    pintar_grupos(a, col, 0.3, 3)
    a.add_patch(Rectangle(recuadro[:2], 2 * R, 2 * R, fill=False, edgecolor="k", lw=1.5, ls="--"))
    adornar(a, tit, letra)

# Panel C: acercamiento con los dos métodos superpuestos
a = ax[2]
recorte = gpd.GeoDataFrame(geometry=[gpd.GeoSeries.from_xy([recuadro[0], recuadro[2]], [recuadro[1], recuadro[3]]).union_all().envelope], crs=zona.crs)
mapa_base(a, recorte, alpha=0.8, margen=0, zoom=11)
mm[mm.hdbscan == -1].plot(ax=a, color="0.55", markersize=2, alpha=0.5)
dentro_rec = mm[(mm.geometry.x.between(recuadro[0], recuadro[2])) & (mm.geometry.y.between(recuadro[1], recuadro[3]))]
for g, sub in dentro_rec[dentro_rec.dbscan >= 0].groupby("dbscan"):
    if len(sub) >= 3:
        gpd.GeoSeries([sub.union_all().convex_hull], crs=zona.crs).boundary.plot(ax=a, color="#A32D2D", lw=1.5)
dentro_rec[dentro_rec.hdbscan >= 0].plot(ax=a, color=[colores_grupo(g % 20) for g in dentro_rec.loc[dentro_rec.hdbscan >= 0, "hdbscan"]],
                                         markersize=8, edgecolor="k", linewidth=0.2)
a.set_xlim(recuadro[0], recuadro[2]); a.set_ylim(recuadro[1], recuadro[3])     # volver al recuadro tras dibujar
a.legend(handles=[Line2D([], [], marker="o", ls="", color="#bcbd22", mec="k", label="Focos HDBSCAN (colores)"),
                  Line2D([], [], color="#A32D2D", lw=1.5, label="Grupos DBSCAN (contorno)"),
                  Line2D([], [], marker="o", ls="", color="0.55", label="Ruido")], loc="lower left")
adornar(a, "Acercamiento (60 × 60 km)", "C", km=10)
plt.tight_layout(); plt.savefig(FIG / "p12_dbscan_hdbscan.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿dónde quedan los focos? ¿Coinciden con tus cuencas seleccionadas o con algún río principal?_")

md(r"""
## 3. K-means
Divide los eventos en exactamente k grupos, minimizando la distancia de cada evento al centro de su grupo. Siempre encuentra k grupos, aunque los datos no tengan grupos reales: sirve para **regionalizar**, no para probar que hay focos.

Para elegir k:
- **Regla del codo:** la inercia (suma de distancias al centro) baja al aumentar k; se busca el punto donde deja de bajar mucho.
- **Coeficiente de silueta:** qué tan bien separado está cada evento de los otros grupos (−1 a 1; más alto = mejor). Se calcula sobre una muestra de 5000 eventos para que no tarde.
""")

code(r"""
ks = range(2, 11)
inercia, silueta = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(xy)
    inercia.append(km.inertia_)
    silueta.append(silhouette_score(xy, km.labels_, sample_size=5000, random_state=42))
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(ks, inercia, "o-"); ax[0].set_title("Regla del codo"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inercia")
ax[1].plot(ks, silueta, "o-"); ax[1].set_title("Coeficiente de silueta"); ax[1].set_xlabel("k")
plt.tight_layout(); plt.savefig(FIG / "p13_kmeans_k.png", dpi=200, bbox_inches="tight")
pd.DataFrame({"k": list(ks), "silueta": silueta}).round(3).set_index("k").T
""")

code(r"""
K_ELEGIDO = 4   # cámbialo según el codo y la silueta
mm["kmeans"] = KMeans(n_clusters=K_ELEGIDO, n_init=10, random_state=42).fit_predict(xy)

fig, ax = plt.subplots(figsize=(7, 8))
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
mm.plot(ax=ax, column="kmeans", categorical=True, cmap="Set1", markersize=1.2, legend=True,
        legend_kwds={"loc": "lower left", "title": "Región", "markerscale": 4})
centros_k = KMeans(n_clusters=K_ELEGIDO, n_init=10, random_state=42).fit(xy).cluster_centers_
ax.scatter(centros_k[:, 0], centros_k[:, 1], marker="X", s=150, c="k", edgecolors="w", linewidths=1.2, zorder=5)
adornar(ax, f"Regiones K-means (k = {K_ELEGIDO}); X = centro de cada región")
plt.savefig(FIG / "p14_kmeans.png", dpi=200, bbox_inches="tight")

# ¿En qué se diferencian las regiones? Composición por año, tamaño y llegada al cauce
mm.groupby("kmeans").agg(eventos=("kmeans", "size"),
                         pct_2026=("Anio", lambda s: (s == 2026).mean() * 100),
                         area_mediana_m2=("Area_m2", "median"),
                         pct_llega=("Pre_etiq", lambda s: (s == "Probable Si").mean() * 100)).round(1)
""")

md("**Mi interpretación:** _¿las regiones tienen sentido geológico o geomorfológico? ¿Alguna tiene más eventos que llegan al cauce?_")

md(r"""
## 4. K no homogénea: ¿heterogeneidad o interacción?
La K de Ripley de la parte 2 supone intensidad constante. Si los deslizamientos se concentran solo porque hay laderas más propensas, la K sale "agrupada" aunque cada evento sea independiente.

La **K no homogénea** divide cada par de eventos por la intensidad en esos dos lugares:

$$K_{inh}(d) = \frac{1}{|W|}\sum_{i \ne j} \frac{\mathbf{1}(d_{ij} \le d)}{\lambda(x_i)\,\lambda(x_j)}$$

Aquí λ(s) es el kernel de Silverman (~escala regional). Las simulaciones de la envolvente ya no son CSR: son puntos generados **con esa misma intensidad variable** (proceso de Poisson no homogéneo).

- Si L(d) − d queda **dentro** de la envolvente, el agrupamiento se explica por la variación regional de la intensidad.
- Si queda **por encima**, hay agrupamiento adicional a escalas menores que el ancho de banda: interacción entre eventos (por ejemplo, un mismo aguacero) o un factor local que la intensidad regional no captura.

Sin corrección de borde y con λ estimada de los mismos datos: es una aproximación exploratoria.
""")

code(r"""
from shapely import contains_xy
from sklearn.neighbors import KernelDensity

rng = np.random.default_rng(42)
h = xy.std(axis=0, ddof=1).mean() * n ** (-1 / 6)            # Silverman, igual que en la parte 2
kde = KernelDensity(bandwidth=h, kernel="gaussian", rtol=1e-3).fit(xy)
lam_obs = np.exp(kde.score_samples(xy)) * n                   # eventos/m² en cada evento

# Malla de 1 km con la intensidad, para simular el proceso no homogéneo
RES = 1000
gx = np.arange(xmin + RES / 2, xmax, RES); gy = np.arange(ymin + RES / 2, ymax, RES)
GX, GY = np.meshgrid(gx, gy)
dentro = contains_xy(ventana, GX, GY)
celdas = np.column_stack([GX[dentro], GY[dentro]])
lam_celdas = np.exp(kde.score_samples(celdas)) * n
prob = lam_celdas / lam_celdas.sum()
print(f"Ancho de banda: {h / 1e3:.1f} km | λ en los eventos: {lam_obs.min() * 1e6:.3f} a {lam_obs.max() * 1e6:.2f} eventos/km²")

DMAX = 10_000
dist = np.linspace(250, DMAX, 40)

def L_inh(p, lam):
    pares = cKDTree(p).sparse_distance_matrix(cKDTree(p), DMAX, output_type="ndarray")
    pares = pares[pares["i"] != pares["j"]]
    w = 1 / (lam[pares["i"]] * lam[pares["j"]])
    orden_ = np.argsort(pares["v"])
    acum = np.concatenate([[0], np.cumsum(w[orden_])])
    k = acum[np.searchsorted(pares["v"][orden_], dist, side="right")] / A
    return np.sqrt(k / np.pi) - dist

def simular():
    idx = rng.choice(len(celdas), size=n, p=prob)
    p = celdas[idx] + rng.uniform(-RES / 2, RES / 2, size=(n, 2))
    return p, lam_celdas[idx]

obs_inh = L_inh(xy, lam_obs)
sims_inh = np.array([L_inh(*simular()) for _ in range(19)])
""")

code(r"""
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.fill_between(dist / 1e3, sims_inh.min(0), sims_inh.max(0), color="0.8", label="Envolvente (Poisson no homogéneo)")
ax.plot(dist / 1e3, sims_inh.mean(0), "k--", lw=0.8, label="Media simulada")
ax.plot(dist / 1e3, obs_inh, "r", lw=1.5, label="Observado")
ax.set_xlabel("d (km)"); ax.set_ylabel("L_inh(d) − d (m)"); ax.legend()
ax.set_title(f"K no homogénea (λ con kernel de {h / 1e3:.1f} km)")
plt.tight_layout(); plt.savefig(FIG / "p15_k_no_homogenea.png", dpi=200, bbox_inches="tight")

fuera = obs_inh > sims_inh.max(0)
print(f"Por encima de la envolvente en {fuera.sum()} de {len(dist)} distancias"
      + (f" (de {dist[fuera].min() / 1e3:.2f} a {dist[fuera].max() / 1e3:.1f} km)" if fuera.any() else ""))
""")

md("""
**Mi interpretación:**
- _Compara con la L(d) − d de la parte 2: ¿cuánto agrupamiento desapareció al tener en cuenta la intensidad regional?_
- _¿Lo que queda podría deberse a que un mismo evento de lluvia dispara varios deslizamientos cerca? ¿Cómo lo revisarías con las fechas de mapeo?_
""")

code(r"""
# Se guardan los eventos con sus etiquetas de grupo para hacer los mapas en ArcGIS
mm[["ID_pol", "Anio", "Mes", "Zona", "Area_m2", "Pre_etiq", "dbscan", "hdbscan", "kmeans", "geometry"]].to_file(
    SALIDAS / "eventos_clusters.gpkg", layer="eventos_clusters", driver="GPKG")
print("Guardado:", SALIDAS / "eventos_clusters.gpkg")
""")

guardar(nb, C, sys.argv[1])
