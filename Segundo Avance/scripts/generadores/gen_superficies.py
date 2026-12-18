import sys
from comun_nb import SETUP, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Superficies (Parte IV)
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

Las partes II y III trataron los eventos como **puntos** y como **conteos por cuenca**. La Parte IV trata variables que existen en **todo el espacio** (superficies o campos continuos) pero que solo se conocen en algunos sitios. Este notebook sigue el capítulo 14 del libro (**Kriging**) con la anomalía de lluvia 2025–2026, el detonante de los eventos:

1. Los datos: anomalía en los centroides de las cuencas
2. Variograma: pepita, meseta y alcance
3. Interpoladores: vecino más cercano (Thiessen), IDW, kriging ordinario y kriging universal, comparados con validación cruzada
4. Superficie de la anomalía y su incertidumbre, y su relación con los eventos

Requiere `pykrige` y `scikit-gstat` (instalados el 9-dic en el entorno `geospatial`).

Después de cada resultado hay una celda **Mi interpretación**.
""")

code(SETUP)

code(r"""
import warnings
warnings.filterwarnings("ignore")
import time
import shapely
import rasterio
import skgstat as skg
from pykrige.ok import OrdinaryKriging
from pykrige.uk import UniversalKriging
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import KFold
from scipy.spatial import cKDTree

zona = gpd.read_file(GDB, layer="zona_estudio")
tabla = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg")
BLOQUES_DEM = [l.strip() for l in open(r"D:\Maestria\Avance2\raster\lista_dtm.txt") if l.strip()]

def elevacion_en(xy):
    # Elevación del DEM ALOS 12.5 m en cada punto, leyendo cada bloque una sola vez (igual que en el notebook 06)
    z = np.full(len(xy), np.nan)
    for ruta in BLOQUES_DEM:
        with rasterio.open(ruta) as src:
            x0b, y0b, x1b, y1b = src.bounds
            sel = np.isnan(z) & (xy[:, 0] > x0b) & (xy[:, 0] < x1b) & (xy[:, 1] > y0b) & (xy[:, 1] < y1b)
            if not sel.any():
                continue
            a = src.read(1).astype(float)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            fil, col = rasterio.transform.rowcol(src.transform, xy[sel, 0], xy[sel, 1])
            z[sel] = a[np.asarray(fil), np.asarray(col)]
    return z
""")

md(r"""
## 1. Los datos: anomalía de lluvia en los centroides
La anomalía 2025–2026 (cuánto más o menos llovió frente a lo normal para esos meses) se calculó con CHIRPS en el **centroide de cada cuenca** (notebook 04). Son 2 444 sitios con valor; entre ellos no sabemos nada. Interpolarla permite ver el campo completo de la lluvia detonante y compararlo con dónde ocurrieron los eventos.

Ojo: CHIRPS ya es una grilla de ~5 km, así que varios centroides comparten celda. Esto se ve en el variograma como un **nugget** (pepita) pequeño.

Se trabaja en **km** para que los números del variograma sean legibles.
""")

code(r"""
VARIABLE = "Anomalia_lluvia_pct"
cen = tabla.geometry.representative_point()
pts = pd.DataFrame({"x": cen.x / 1000, "y": cen.y / 1000, "z": tabla[VARIABLE].values,
                    "elev": tabla["Z_media_m"].values}).dropna().reset_index(drop=True)
print(f"{len(pts)} sitios | {pts.z.nunique()} valores distintos | media {pts.z.mean():.1f} %, desv. {pts.z.std():.1f} %")

fig, ax = plt.subplots(figsize=(8, 8.5))
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
sc = ax.scatter(pts.x * 1000, pts.y * 1000, c=pts.z, cmap="RdBu", vmin=-25, vmax=25, s=6)
plt.colorbar(sc, ax=ax, shrink=0.6, label="Anomalía de lluvia 2025–2026 (%)")
adornar(ax, "Anomalía de lluvia en los centroides de las cuencas")
plt.tight_layout(); plt.savefig(FIG / "s01_anomalia_puntos.png", dpi=200, bbox_inches="tight")
""")

md(r"""
## 2. Variograma
El **semivariograma** mide cuánto se parecen dos sitios según la distancia que los separa:

$$\gamma(h) = \frac{1}{2N(h)} \sum_{d_{ij} \approx h} (z_i - z_j)^2$$

- **Pepita (nugget):** diferencia entre sitios casi pegados (error de medición o variación a escala menor que la del muestreo).
- **Meseta (sill):** varianza total, a la que llega γ cuando los sitios ya no se parecen.
- **Alcance (range):** distancia a la que se llega a la meseta. Más allá de ahí, la anomalía de un sitio no dice nada de la de otro.

Se ajustan tres modelos (esférico, exponencial y gaussiano) y se elige el de menor error.
""")

code(r"""
MAXLAG = 150      # km: mitad de la extensión aproximada de la zona
coords = pts[["x", "y"]].values
modelos_v = {}
for m in ["spherical", "exponential", "gaussian"]:
    modelos_v[m] = skg.Variogram(coords, pts.z.values, model=m, n_lags=25, maxlag=MAXLAG, use_nugget=True)
    print(f"{m:12s} RMSE del ajuste = {modelos_v[m].rmse:.2f} | " +
          ", ".join(f"{k} = {v:.1f}" for k, v in modelos_v[m].describe().items() if k in ("effective_range", "sill", "nugget")))
# El gaussiano sin pepita es muy plano cerca del origen: con sitios a ~2 km el sistema de kriging queda casi singular
# y las predicciones explotan (RMSE de miles en la validación). Solo se acepta si tiene pepita.
validos = {m: V_ for m, V_ in modelos_v.items()
           if not (m == "gaussian" and V_.describe()["nugget"] < 0.01 * V_.describe()["sill"])}
if len(validos) < len(modelos_v):
    print("Se descarta el gaussiano: pepita = 0 -> kriging numéricamente inestable")
mejor_v = min(validos, key=lambda m: validos[m].rmse)
V = modelos_v[mejor_v]
par = V.describe()
print(f"\nModelo elegido: {mejor_v} | alcance {par['effective_range']:.0f} km, meseta {par['sill']:.1f}, pepita {par['nugget']:.1f}")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
h = V.bins
ax[0].plot(h, V.experimental, "o", color="k", label="Experimental")
hh = np.linspace(0, MAXLAG, 200)
for m, col in zip(modelos_v, ["#A8442A", "#1F6F66", "#8E7CC3"]):
    ax[0].plot(hh, modelos_v[m].fitted_model(hh), color=col, lw=2 if m == mejor_v else 1, label=f"{m} (RMSE {modelos_v[m].rmse:.1f})")
ax[0].axvline(par["effective_range"], ls="--", c="0.5"); ax[0].text(par["effective_range"], ax[0].get_ylim()[0], " alcance", va="bottom", color="0.4")
ax[0].set_xlabel("Distancia h (km)"); ax[0].set_ylabel("Semivarianza γ(h)"); ax[0].legend()
ax[0].set_title("A. Semivariograma de la anomalía de lluvia", loc="left")
ax[1].bar(h, V.bin_count, width=MAXLAG / 25 * 0.8, color="0.6")
ax[1].set_xlabel("Distancia h (km)"); ax[1].set_ylabel("Pares de puntos"); ax[1].set_title("B. Pares por clase de distancia", loc="left")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "s02_variograma.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿a qué distancia deja de parecerse la anomalía entre sitios? ¿Es grande la pepita frente a la meseta?_")

md(r"""
## 3. Interpoladores y validación cruzada
Se comparan cuatro formas de estimar la anomalía en un sitio sin dato:
- **Vecino más cercano (polígonos de Thiessen o Voronoi):** cada sitio toma el valor del centroide más cercano. Superficie en escalones, sin suavizar.
- **IDW** (inverso de la distancia): promedio de los 12 vecinos pesado por 1/d². No usa el variograma ni da error.
- **Kriging ordinario (OK):** pesos que salen del variograma; supone media constante y da la **varianza** del error.
- **Kriging universal (UK), con deriva externa:** como OK, pero la media cambia con la **elevación** (deriva). La lluvia en los Andes depende de la altura (efecto orográfico). Se programa a mano (función `kriging_deriva`) con las 40 vecinas más cercanas, resolviendo para cada sitio el sistema

$$\begin{bmatrix}\Gamma & \mathbf{1} & \mathbf{e}\\ \mathbf{1}^T & 0 & 0\\ \mathbf{e}^T & 0 & 0\end{bmatrix}\begin{bmatrix}\lambda\\ \mu_0\\ \mu_1\end{bmatrix} = \begin{bmatrix}\gamma_0\\ 1\\ e_0\end{bmatrix}$$

donde Γ es la semivarianza entre las vecinas, γ₀ entre ellas y el sitio, y **e** su elevación. Las dos últimas filas obligan a que los pesos sumen 1 y a que reproduzcan la elevación del sitio (sin sesgo). La varianza es σ² = λᵀγ₀ + μ₀ + μ₁e₀.

**Validación cruzada de 10 particiones:** se esconde el 10 % de los sitios, se predice con el resto y se mide el error. Gana el de menor RMSE.
""")

code(r"""
def parametros_pykrige(V):
    d = V.describe()
    return {"psill": d["sill"], "range": d["effective_range"], "nugget": d["nugget"]}
MODELO_PK = {"spherical": "spherical", "exponential": "exponential", "gaussian": "gaussian"}[mejor_v]
VP = parametros_pykrige(V)

def kriging_deriva(ent, xs, ys, es, vecinas=40):
    # Kriging universal con deriva externa (elevación), con las vecinas más cercanas. Devuelve predicción y varianza.
    gamma = lambda h: np.asarray(V.fitted_model(np.ravel(h).astype(float))).reshape(np.shape(h))   # distancia (km) -> semivarianza
    xy_e = np.column_stack([ent.x, ent.y]); z_e = ent.z.values
    e_e = (ent.elev.values - ent.elev.mean()) / ent.elev.std()      # elevación estandarizada: sistema mejor condicionado
    e_p = (np.asarray(es) - ent.elev.mean()) / ent.elev.std()
    arbol = cKDTree(xy_e)
    dist, idx = arbol.query(np.column_stack([xs, ys]), k=vecinas)
    pred = np.empty(len(xs)); var = np.empty(len(xs))
    for k in range(len(xs)):
        v = idx[k]
        A = np.zeros((vecinas + 2, vecinas + 2))
        G = gamma(np.linalg.norm(xy_e[v][:, None] - xy_e[v][None], axis=2))
        np.fill_diagonal(G, 0)                  # γ(0) = 0 para el mismo sitio
        A[:vecinas, :vecinas] = G
        A[:vecinas, vecinas] = A[vecinas, :vecinas] = 1
        A[:vecinas, vecinas + 1] = A[vecinas + 1, :vecinas] = e_e[v]
        b = np.concatenate([gamma(dist[k]), [1, e_p[k]]])
        sol = np.linalg.lstsq(A, b, rcond=None)[0]     # lstsq: tolera sitios repetidos en la misma celda CHIRPS
        pred[k] = sol[:vecinas] @ z_e[v]
        var[k] = sol @ b
    return pred, var

def predecir(metodo, ent, pru):
    if metodo == "Thiessen":
        return KNeighborsRegressor(n_neighbors=1).fit(ent[["x", "y"]], ent.z).predict(pru[["x", "y"]])
    if metodo == "IDW":
        m = KNeighborsRegressor(n_neighbors=12, weights=lambda d: 1 / np.maximum(d, 1e-6) ** 2).fit(ent[["x", "y"]], ent.z)
        return m.predict(pru[["x", "y"]])
    if metodo == "OK":
        ok = OrdinaryKriging(ent.x, ent.y, ent.z, variogram_model=MODELO_PK, variogram_parameters=VP)
        return ok.execute("points", pru.x.values, pru.y.values, n_closest_points=40, backend="loop")[0].data
    if metodo == "UK":
        return kriging_deriva(ent, pru.x.values, pru.y.values, pru.elev.values)[0]

t = time.time()
filas = []
pred_cv = {m: np.full(len(pts), np.nan) for m in ["Thiessen", "IDW", "OK", "UK"]}
for k, (i_e, i_p) in enumerate(KFold(10, shuffle=True, random_state=42).split(pts)):
    for m in pred_cv:
        pred_cv[m][i_p] = predecir(m, pts.iloc[i_e], pts.iloc[i_p])
for m, p in pred_cv.items():
    e = p - pts.z.values
    filas.append(dict(Metodo=m, RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)), Sesgo=e.mean(), R2=1 - np.sum(e ** 2) / np.sum((pts.z - pts.z.mean()) ** 2)))
cv = pd.DataFrame(filas).sort_values("RMSE").reset_index(drop=True)
cv.to_csv(SALIDAS / "superficies_validacion.csv", index=False)
print(f"Validación cruzada lista en {time.time() - t:.0f} s")
cv.round(3)
""")

code(r"""
fig, axs = plt.subplots(1, 4, figsize=(18, 4.6), sharex=True, sharey=True)
lim = [pts.z.min() - 2, pts.z.max() + 2]
for a, m in zip(axs, cv.Metodo):
    a.scatter(pts.z, pred_cv[m], s=3, alpha=0.4, color="#1F6F66")
    a.plot(lim, lim, "k--", lw=0.8)
    r = cv.set_index("Metodo").loc[m]
    a.set_title(f"{m}: RMSE {r.RMSE:.2f}, R² {r.R2:.2f}", loc="left")
    a.set_xlabel("Observada (%)"); a.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Predicha en validación cruzada (%)")
plt.tight_layout(); plt.savefig(FIG / "s03_validacion_cruzada.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿cuál interpolador gana? ¿Ayuda la elevación como deriva? ¿Cuánto mejora el kriging frente al vecino más cercano?_")

md(r"""
## 4. Superficie de la anomalía y su incertidumbre
Se predice en una malla de 2 km sobre toda la zona de estudio con el mejor kriging. El kriging, a diferencia del IDW, entrega también la **desviación estándar** de la predicción: es baja cerca de los centroides y crece lejos de ellos (por ejemplo, fuera de las cuencas seleccionadas).
""")

code(r"""
PASO = 2.0    # km
ventana = zona.union_all()
x0, y0, x1, y1 = ventana.bounds
gx, gy = np.meshgrid(np.arange(x0 / 1000, x1 / 1000, PASO), np.arange(y0 / 1000, y1 / 1000, PASO))
dentro = shapely.contains_xy(ventana, gx.ravel() * 1000, gy.ravel() * 1000)

kriging_final = "UK" if cv.set_index("Metodo").loc["UK", "RMSE"] < cv.set_index("Metodo").loc["OK", "RMSE"] else "OK"
t = time.time()
if kriging_final == "UK":
    elev_malla = elevacion_en(np.column_stack([gx.ravel()[dentro], gy.ravel()[dentro]]) * 1000)
    ok_malla = ~np.isnan(elev_malla)
    xs, ys, es = gx.ravel()[dentro][ok_malla], gy.ravel()[dentro][ok_malla], elev_malla[ok_malla]
    zp, ss = kriging_deriva(pts, xs, ys, es)
else:
    xs, ys = gx.ravel()[dentro], gy.ravel()[dentro]
    ok = OrdinaryKriging(pts.x, pts.y, pts.z, variogram_model=MODELO_PK, variogram_parameters=VP)
    zp, ss = ok.execute("points", xs, ys, n_closest_points=40, backend="loop")
print(f"{kriging_final} en {len(xs)} nodos: {time.time() - t:.0f} s")
superficie = gpd.GeoDataFrame({"anomalia": np.asarray(zp), "desv": np.sqrt(np.maximum(np.asarray(ss), 0))},
                              geometry=gpd.points_from_xy(xs * 1000, ys * 1000), crs=zona.crs)
superficie.to_file(SALIDAS / "superficie_anomalia_kriging.gpkg", driver="GPKG")
celdas = superficie.geometry.buffer(PASO * 500, cap_style="square")      # cada nodo como un cuadrado de 2 km (para los mapas)

mm = gpd.read_file(GDB, layer="MenM_puntos")
fig, ax = plt.subplots(1, 2, figsize=(16, 8.5))
for a, col, tit, kw, letra in [(ax[0], "anomalia", f"Anomalía de lluvia 2025–2026 ({kriging_final})", dict(cmap="RdBu", vmin=-25, vmax=25), "A"),
                               (ax[1], "desv", "Desviación estándar del kriging", dict(cmap="viridis"), "B")]:
    mapa_base(a, zona, alpha=0.4)
    superficie.set_geometry(celdas).plot(ax=a, column=col, lw=0, legend=True, legend_kwds={"shrink": 0.6}, **kw)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    if col == "anomalia":
        mm.plot(ax=a, markersize=0.15, color="k", alpha=0.35)
    adornar(a, tit, letra)
plt.tight_layout(); plt.savefig(FIG / "s04_superficie_kriging.png", dpi=200, bbox_inches="tight")
""")

code(r"""
# Las tres superficies lado a lado: vecino más cercano (Thiessen), IDW y kriging
xy_malla = np.column_stack([xs, ys])
superficie["thiessen"] = KNeighborsRegressor(n_neighbors=1).fit(pts[["x", "y"]], pts.z).predict(xy_malla)
superficie["idw"] = KNeighborsRegressor(n_neighbors=12, weights=lambda d: 1 / np.maximum(d, 1e-6) ** 2).fit(pts[["x", "y"]], pts.z).predict(xy_malla)
fig, ax = plt.subplots(1, 3, figsize=(22, 8.5))
for a, col, tit, letra in [(ax[0], "thiessen", "Vecino más cercano (Thiessen)", "A"), (ax[1], "idw", "IDW (p = 2, 12 vecinos)", "B"),
                           (ax[2], "anomalia", f"Kriging {'universal' if kriging_final == 'UK' else 'ordinario'}", "C")]:
    mapa_base(a, zona, alpha=0.4)
    superficie.set_geometry(celdas).plot(ax=a, column=col, lw=0, cmap="RdBu", vmin=-25, vmax=25)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    adornar(a, tit, letra)
plt.tight_layout()
fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-25, 25), cmap="RdBu"), ax=ax, shrink=0.6, pad=0.01, label="Anomalía (%)")   # una barra para los 3
plt.savefig(FIG / "s05_comparacion_superficies.png", dpi=200, bbox_inches="tight")
""")

code(r"""
# ¿Los eventos cayeron donde llovió más de lo normal? Anomalía interpolada en cada evento vs en toda la zona
arbol = cKDTree(np.column_stack([superficie.geometry.x, superficie.geometry.y]))
_, idx = arbol.query(np.column_stack([mm.geometry.x, mm.geometry.y]))
en_eventos = superficie.anomalia.values[idx]
print(f"Anomalía mediana en los eventos: {np.median(en_eventos):.1f} % | en toda la zona: {superficie.anomalia.median():.1f} %")
print(f"Eventos donde llovió más de lo normal (anomalía > 0): {(en_eventos > 0).mean():.0%} | área con anomalía > 0: {(superficie.anomalia > 0).mean():.0%}")
""")

md("**Mi interpretación:** _¿dónde llovió más de lo normal? ¿Coincide con los focos de eventos? ¿Dónde es más incierta la superficie y por qué?_")

md(r"""
**Mi interpretación final:** _¿qué agrega la superficie de lluvia a lo que ya sabías por puntos y por cuencas? ¿La anomalía ayuda a explicar dónde ocurrieron los eventos?_

**Notas**
- La anomalía viene de CHIRPS (~5 km): el kriging no agrega resolución, solo suaviza entre centroides y estima la incertidumbre.
- Siguientes capítulos del libro (no incluidos en este avance): procesos gaussianos, INLA, LGCP y GPBoost.
""")

guardar(nb, C, sys.argv[1])
