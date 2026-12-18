import sys
from comun_nb import SETUP, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Modelo binomial de puntos
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

El análisis de patrones (partes 1 a 3) mostró **dónde** se agrupan los movimientos en masa. Este notebook pregunta **por qué ahí**: compara los sitios con evento (**presencias**) contra sitios sin evento (**ausencias**) con una **regresión logística** (GLM binomial).

1. Presencias y ausencias
2. Variables en cada punto (raster) y de la cuenca que lo contiene
3. Colinealidad
4. Regresión logística: coeficientes, razones de odds y valores p
5. Validación: curva ROC y AUC (aleatoria y por bloques espaciales)
6. Mapa de probabilidad

Después de cada resultado hay una celda **Mi interpretación**.
""")

code(SETUP)

code(r"""
import warnings
warnings.filterwarnings("ignore")
import time
import shapely
import rasterio
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

P = Path(r"D:\Maestria_represamientos\Maestria\Proyecto_Geoespacial\datos")
DEM = r"D:\Maestria\Avance2\raster\dtm_alos12m.vrt"                                    # mosaico virtual de los 53 bloques ALOS 12 m
IC = r"D:\Maestria\SedInConnect\RedCompleta_ALOS12m\IC_RedCompleta_ALOS12m.tif"        # IC calibrado (red completa)

zona = gpd.read_file(GDB, layer="zona_estudio")
puntos = gpd.read_file(GDB, layer="MenM_puntos")
tabla = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg")
tabla["log_Vf"] = np.log(tabla["Vf_mediana"])
""")

md(r"""
## 1. Presencias y ausencias
- **Presencias (1):** los movimientos en masa (sin repetidos) que caen dentro de las 2 444 cuencas.
- **Ausencias (0):** puntos al azar dentro de las mismas cuencas, a **más de 1 km** de cualquier evento. La distancia evita marcar como "sin evento" un sitio que está pegado a uno (probablemente con las mismas condiciones).
- Se usa **la misma cantidad** de ausencias que de presencias (diseño 1:1). Por eso la probabilidad que da el modelo es **relativa** (sirve para comparar sitios), no la probabilidad real de que ocurra un evento.

`DIST_MIN` y `RAZON` se pueden cambiar para ver si el resultado depende de ellos.
""")

code(r"""
DIST_MIN = 1_000      # m
RAZON = 1             # ausencias por cada presencia
SEMILLA = 42

mm = puntos[~puntos.geometry.to_wkb().duplicated()]
pres = gpd.sjoin(mm[["geometry"]], tabla[["ID_Salida", "geometry"]], predicate="within").drop(columns="index_right")
xy_pres = np.column_stack([pres.geometry.x, pres.geometry.y])

region = tabla.union_all()
shapely.prepare(region)
arbol = cKDTree(xy_pres)                         # para medir rápido la distancia al evento más cercano
rng = np.random.default_rng(SEMILLA)
x0, y0, x1, y1 = region.bounds
xy_aus = np.empty((0, 2))
while len(xy_aus) < RAZON * len(pres):
    cand = np.column_stack([rng.uniform(x0, x1, 200_000), rng.uniform(y0, y1, 200_000)])
    cand = cand[shapely.contains_xy(region, cand[:, 0], cand[:, 1])]       # dentro de alguna cuenca
    d, _ = arbol.query(cand)
    xy_aus = np.vstack([xy_aus, cand[d >= DIST_MIN]])                       # lejos de los eventos
xy_aus = xy_aus[: RAZON * len(pres)]

muestra = gpd.GeoDataFrame({"y": np.r_[np.ones(len(xy_pres)), np.zeros(len(xy_aus))].astype(int)},
                           geometry=gpd.points_from_xy(*np.vstack([xy_pres, xy_aus]).T), crs=tabla.crs)
muestra = gpd.sjoin(muestra, tabla[["ID_Salida", "geometry"]], predicate="within").drop(columns="index_right").reset_index(drop=True)
print(f"Presencias: {(muestra.y == 1).sum()} | ausencias: {(muestra.y == 0).sum()} | área de las cuencas: {region.area / 1e6:,.0f} km²")
""")

code(r"""
fig, ax = plt.subplots(figsize=(9, 9))
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
tabla.boundary.plot(ax=ax, color="0.5", lw=0.1)
muestra[muestra.y == 0].plot(ax=ax, markersize=0.6, color="#2c7bb6", alpha=0.6)
muestra[muestra.y == 1].plot(ax=ax, markersize=0.6, color="#d7191c", alpha=0.6)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color="#d7191c", label=f"Presencia (1): {(muestra.y == 1).sum():,}"),
                   Line2D([], [], marker="o", ls="", color="#2c7bb6", label=f"Ausencia (0): {(muestra.y == 0).sum():,}")],
          loc="lower left", markerscale=1.5)
adornar(ax, f"Presencias y ausencias (ausencias a ≥ {DIST_MIN / 1000:.0f} km de un evento)")
plt.tight_layout(); plt.savefig(FIG / "p16_presencias_ausencias.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿las ausencias cubren bien las cuencas? ¿Hay zonas sin ausencias porque todo está a menos de 1 km de un evento?_")

md(r"""
## 2. Variables en cada punto
Dos tipos de variables:
- **Del punto** (cambian dentro de la cuenca), leídas del raster o medidas desde el punto: **pendiente** (calculada del DEM ALOS 12 m con diferencias centrales), **IC** (conectividad calibrada), **elevación**, **distancia a la falla** y **a la vía** más cercanas, y la **geología** en el punto.
- **De la cuenca** que contiene el punto: log Vf, integral hipsométrica, densidad de drenaje, curvatura en planta, lluvia media y anomalía de lluvia. Son las mismas del análisis de áreas.

En el análisis de áreas se usó el % conectado en vez de la pendiente porque estaban muy correlacionados **a nivel de cuenca**. En el punto pueden entrar los dos si el VIF lo permite: se revisa abajo.
""")

code(r"""
def leer_raster(ruta, xy):
    # Valor del raster en cada punto (vecino más cercano). Los puntos se ordenan para leer los bloques en orden.
    orden = np.lexsort((xy[:, 0], -xy[:, 1]))
    with rasterio.open(ruta) as src:
        v = np.array([s[0] for s in src.sample(xy[orden])], dtype=float)
        if src.nodata is not None:
            v[v == src.nodata] = np.nan
    salida = np.empty_like(v); salida[orden] = v
    return salida

BLOQUES_DEM = [l.strip() for l in open(r"D:\Maestria\Avance2\raster\lista_dtm.txt") if l.strip()]

def elevacion_y_pendiente(xy):
    # Se abre cada bloque del DEM UNA vez y se leen ahí todos los puntos que caen en él (mucho más rápido que punto a punto).
    # Pendiente (°) con las 4 celdas vecinas: dz/dx y dz/dy por diferencias centrales.
    z = np.full(len(xy), np.nan); pend = np.full(len(xy), np.nan)
    for ruta in BLOQUES_DEM:
        with rasterio.open(ruta) as src:
            x0b, y0b, x1b, y1b = src.bounds
            r = src.res[0]
            sel = np.isnan(z) & (xy[:, 0] > x0b + r) & (xy[:, 0] < x1b - r) & (xy[:, 1] > y0b + r) & (xy[:, 1] < y1b - r)
            if not sel.any():
                continue
            a = src.read(1).astype(float)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            fil, col = rasterio.transform.rowcol(src.transform, xy[sel, 0], xy[sel, 1])
            fil, col = np.asarray(fil), np.asarray(col)
        gx = (a[fil, col + 1] - a[fil, col - 1]) / (2 * r)
        gy = (a[fil - 1, col] - a[fil + 1, col]) / (2 * r)
        z[sel] = a[fil, col]
        pend[sel] = np.degrees(np.arctan(np.hypot(gx, gy)))
    return z, pend

fallas = gpd.read_file(P / "03_poligonos" / "geologia_fallas.gpkg", layer="fallas_atlas2020").to_crs(tabla.crs)
vias = gpd.read_file(P / "03_poligonos" / "vias_igac.gpkg", layer="vias_igac_500k").to_crs(tabla.crs)
geo = gpd.read_file(P / "03_poligonos" / "geologia_fallas.gpkg", layer="geologia_atlas2020").to_crs(tabla.crs)
GRUPOS = {"Sedimentaria": "Sedimentaria", "Depósito aluvial": "Sedimentaria", "Depósito coluvial y abanico": "Sedimentaria",
          "Otros depósitos cuaternarios": "Sedimentaria", "Volcánica y volcanoclástica": "Volcanica",
          "Ígnea intrusiva": "Ignea", "Metamórfica": "Metamorfica"}     # el mismo agrupamiento del análisis de áreas
geo["Grupo"] = geo["Grupo_roca"].map(GRUPOS)

def variables_del_punto(gdf):
    t = time.time()
    xy = np.column_stack([gdf.geometry.x, gdf.geometry.y])
    v = pd.DataFrame(index=gdf.index)
    v["Elevacion"], v["Pendiente"] = elevacion_y_pendiente(xy)
    v["IC"] = leer_raster(IC, xy)
    v["Dist_falla_pt_km"] = gdf.geometry.distance(fallas.union_all()).values / 1e3
    v["Dist_via_pt_km"] = gdf.geometry.distance(vias.union_all()).values / 1e3
    g = gpd.sjoin(gdf[["geometry"]], geo[["Grupo", "geometry"]], predicate="within", how="left")
    g = g[~g.index.duplicated()]["Grupo"].fillna("Sedimentaria")
    for grupo in ["Ignea", "Metamorfica", "Volcanica"]:                       # Sedimentaria = referencia
        v[f"Geo_{grupo}_pt"] = (g == grupo).astype(int).values
    print(f"Variables del punto listas en {time.time() - t:.0f} s")
    return v

DE_CUENCA = ["log_Vf", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media", "Lluvia_media_anual_mm", "Anomalia_lluvia_pct"]
muestra = pd.concat([muestra, variables_del_punto(muestra)], axis=1)
muestra = muestra.merge(tabla[["ID_Salida"] + DE_CUENCA], on="ID_Salida", how="left")
print("Faltantes por variable:"); print(muestra.isna().sum()[lambda s: s > 0].to_string())
""")

code(r"""
# ¿En qué se diferencian presencias y ausencias? (medianas)
DEL_PUNTO = ["Pendiente", "IC", "Elevacion", "Dist_falla_pt_km", "Dist_via_pt_km"]
muestra.groupby("y")[DEL_PUNTO + DE_CUENCA].median().T.rename(columns={0: "Ausencia", 1: "Presencia"}).round(2)
""")

code(r"""
fig, axs = plt.subplots(2, 6, figsize=(20, 6.5))
for a, v in zip(axs.ravel(), DEL_PUNTO + DE_CUENCA + ["Geo"]):
    if v == "Geo":
        g = muestra[["Geo_Ignea_pt", "Geo_Metamorfica_pt", "Geo_Volcanica_pt"]].groupby(muestra.y).mean()
        g["Sedimentaria"] = 1 - g.sum(axis=1)
        g.T.rename(columns={0: "Ausencia", 1: "Presencia"}).plot.bar(ax=a, color=["#2c7bb6", "#d7191c"], legend=False)
        a.set_title("Geología (fracción)"); a.tick_params(axis="x", labelsize=7, rotation=30)
        continue
    datos_v = [muestra.loc[muestra.y == k, v].dropna() for k in (0, 1)]
    bp = a.boxplot(datos_v, labels=["Ausencia", "Presencia"], showfliers=False, patch_artist=True, widths=0.6)
    for caja, col in zip(bp["boxes"], ["#2c7bb6", "#d7191c"]):
        caja.set_facecolor(col); caja.set_alpha(0.6)
    a.set_title(v, fontsize=10)
for a in axs.ravel(): a.spines[["top", "right"]].set_visible(False)
plt.suptitle("Presencias vs ausencias en cada variable", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "p17_cajas_presencia.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿en qué variables se separan más las presencias de las ausencias? ¿Era lo que esperabas?_")

md(r"""
## 3. Colinealidad
Igual que en áreas: Spearman entre variables y VIF (< 5 está bien). Las continuas se estandarizan para comparar coeficientes.
""")

code(r"""
VARS_P = ["Pendiente", "IC", "Elevacion", "Dist_falla_pt_km", "Dist_via_pt_km",
          "log_Vf", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media", "Lluvia_media_anual_mm", "Anomalia_lluvia_pct",
          "Geo_Ignea_pt", "Geo_Metamorfica_pt", "Geo_Volcanica_pt"]
NOM = {"Pendiente": "Pendiente (punto)", "IC": "IC (punto)", "Elevacion": "Elevación (punto)", "Dist_falla_pt_km": "Dist. a falla (punto)",
       "Dist_via_pt_km": "Dist. a vía (punto)", "log_Vf": "log Vf (cuenca)", "Integral_Hipsometrica": "Int. hipsométrica (cuenca)",
       "Densidad_Drenaje_Dd": "Dens. drenaje (cuenca)", "Curv_Plano_media": "Curv. en planta (cuenca)",
       "Lluvia_media_anual_mm": "Lluvia media (cuenca)", "Anomalia_lluvia_pct": "Anomalía lluvia (cuenca)",
       "Geo_Ignea_pt": "Ígnea (punto)", "Geo_Metamorfica_pt": "Metamórfica (punto)", "Geo_Volcanica_pt": "Volcánica (punto)"}

d = muestra.dropna(subset=VARS_P).reset_index(drop=True)
print(f"Puntos con todas las variables: {len(d)} de {len(muestra)} (presencias {(d.y == 1).sum()}, ausencias {(d.y == 0).sum()})")
cont = [v for v in VARS_P if not v.startswith("Geo_")]
media, desv = d[cont].mean(), d[cont].std()
Zp = d[VARS_P].astype(float).copy()
Zp[cont] = (Zp[cont] - media) / desv
corr = d[cont].corr(method="spearman").round(2)
vif = pd.Series([variance_inflation_factor(sm.add_constant(Zp).values, i + 1) for i in range(len(VARS_P))], index=[NOM[v] for v in VARS_P])
print("Pares con |rho| > 0.7:", [(a, b, corr.loc[a, b]) for i, a in enumerate(cont) for b in cont[i + 1:] if abs(corr.loc[a, b]) > 0.7] or "ninguno")
vif.round(2).to_frame("VIF").T
""")

md("**Mi interpretación:** _¿alguna variable tiene VIF alto? Si es así, ¿cuál quitarías?_")

md(r"""
## 4. Regresión logística (GLM binomial)
$$\log\frac{p_i}{1-p_i} = \beta_0 + \beta_1 x_{1i} + \dots$$

- **p** es la probabilidad (relativa) de que el punto sea un evento.
- **Razón de odds OR = exp(β):** cuántas veces cambian las odds de tener un evento cuando la variable sube **una desviación estándar** (o, en la geología, frente a la sedimentaria). OR > 1 aumenta, OR < 1 disminuye.
- Se ajusta con el 70 % de los puntos (**entrenamiento**) y se valida con el 30 % restante (**prueba**).
""")

code(r"""
X = sm.add_constant(Zp.rename(columns=NOM))
yb = d["y"]
i_ent, i_pru = train_test_split(np.arange(len(d)), test_size=0.3, random_state=SEMILLA, stratify=yb)
logit = sm.Logit(yb.iloc[i_ent], X.iloc[i_ent]).fit(disp=0)
print(f"Pseudo-R² de McFadden = {logit.prsquared:.3f} | AIC = {logit.aic:,.0f} | n entrenamiento = {len(i_ent)}")

ic95 = logit.conf_int()
coef_log = pd.DataFrame({"β": logit.params, "OR": np.exp(logit.params), "IC95 inf": np.exp(ic95[0]),
                         "IC95 sup": np.exp(ic95[1]), "z": logit.tvalues, "p": logit.pvalues})
coef_log.to_csv(SALIDAS / "binomial_puntos_coeficientes.csv")
coef_log.round(3)
""")

code(r"""
c = coef_log.drop("const").sort_values("OR")
sig = c["p"] < 0.05
fig, ax = plt.subplots(figsize=(8.5, 6.5))
ax.errorbar(c["OR"], range(len(c)), xerr=[c["OR"] - c["IC95 inf"], c["IC95 sup"] - c["OR"]], fmt="none", ecolor="0.6", capsize=3)
ax.scatter(c["OR"], range(len(c)), c=np.where(sig, "#A8442A", "white"), edgecolors="#A8442A", zorder=3, s=45)
ax.axvline(1, c="k", lw=0.8, ls="--")
ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index)
ax.set_xscale("log"); ax.set_xticks([0.4, 0.5, 0.75, 1, 1.5, 2]); ax.set_xticklabels(["0.4", "0.5", "0.75", "1", "1.5", "2"]); ax.minorticks_off()
ax.set_xlabel("Razón de odds (escala log): >1 más probable un evento, <1 menos probable")
ax.set_title("Regresión logística: efecto de cada variable (relleno = p < 0.05)", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "p18_binomial_or.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué variables aumentan la probabilidad de un evento? ¿Cuáles no son significativas? ¿Coincide con lo que encontraste en el análisis de áreas?_")

md(r"""
## 5. Validación: curva ROC y AUC
- La **curva ROC** muestra, para cada umbral de probabilidad, la fracción de eventos bien detectados (sensibilidad) contra la fracción de ausencias marcadas como evento por error (1 − especificidad).
- El **AUC** es el área bajo esa curva: 0.5 = azar, 0.7–0.8 = aceptable, 0.8–0.9 = bueno, > 0.9 = excelente.

**Ojo con la autocorrelación espacial.** Los puntos de prueba al azar quedan muy cerca de los de entrenamiento (los eventos están agrupados), así que el AUC "aleatorio" es optimista. Una validación más honesta separa por **bloques espaciales**: se divide la zona en cuadros de 20 km, y en cada vuelta se dejan por fuera todos los puntos de algunos cuadros.
""")

code(r"""
p_ent = logit.predict(X.iloc[i_ent]); p_pru = logit.predict(X.iloc[i_pru])
auc_ent, auc_pru = roc_auc_score(yb.iloc[i_ent], p_ent), roc_auc_score(yb.iloc[i_pru], p_pru)

# Validación por bloques espaciales (5 grupos de cuadros de 20 km)
BLOQUE = 20_000
bx, by = (d.geometry.x // BLOQUE).astype(int), (d.geometry.y // BLOQUE).astype(int)
id_bloque = pd.factorize(bx.astype(str) + "_" + by.astype(str))[0]
grupo = np.random.default_rng(SEMILLA).permutation(id_bloque.max() + 1)[id_bloque] % 5
auc_bloques, roc_bloques = [], []
for g in range(5):
    ent, pru = grupo != g, grupo == g
    m = sm.Logit(yb[ent], X[ent]).fit(disp=0)
    pp = m.predict(X[pru])
    auc_bloques.append(roc_auc_score(yb[pru], pp)); roc_bloques.append(roc_curve(yb[pru], pp))
print(f"AUC entrenamiento = {auc_ent:.3f} | prueba al azar = {auc_pru:.3f} | bloques espaciales = {np.mean(auc_bloques):.3f} ± {np.std(auc_bloques):.3f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.1]})
for (yt, pp, lab, col) in [(yb.iloc[i_ent], p_ent, f"Entrenamiento (AUC = {auc_ent:.3f})", "#1F6F66"),
                           (yb.iloc[i_pru], p_pru, f"Prueba al azar (AUC = {auc_pru:.3f})", "#A8442A")]:
    fpr, tpr, _ = roc_curve(yt, pp); ax[0].plot(fpr, tpr, color=col, lw=2, label=lab)
for k, (fpr, tpr, _) in enumerate(roc_bloques):
    ax[0].plot(fpr, tpr, color="0.55", lw=0.8, label=f"Bloques espaciales (AUC = {np.mean(auc_bloques):.3f})" if k == 0 else None)
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="Azar (AUC = 0.5)")
ax[0].set_xlabel("1 − especificidad (falsas alarmas)"); ax[0].set_ylabel("Sensibilidad (eventos detectados)")
ax[0].set_title("A. Curva ROC", loc="left"); ax[0].legend(loc="lower right"); ax[0].spines[["top", "right"]].set_visible(False)
ax[1].hist(p_pru[yb.iloc[i_pru] == 0], bins=40, alpha=0.6, color="#2c7bb6", label="Ausencias")
ax[1].hist(p_pru[yb.iloc[i_pru] == 1], bins=40, alpha=0.6, color="#d7191c", label="Presencias")
ax[1].set_xlabel("Probabilidad predicha (relativa)"); ax[1].set_ylabel("Puntos de prueba")
ax[1].set_title("B. ¿Separa el modelo las dos clases?", loc="left"); ax[1].legend(); ax[1].spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "p19_roc.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué tan bueno es el modelo? ¿Cuánto baja el AUC con los bloques espaciales y qué significa?_")

md(r"""
## 6. Mapa de probabilidad
Se aplica el modelo a una **malla regular de puntos** dentro de las cuencas (cada `PASO` metros) y se mapea la probabilidad predicha. Recuerda: con el diseño 1:1, el valor es **relativo** (alto = condiciones parecidas a las de los sitios con evento).
""")

code(r"""
PASO = 1_500     # m
gx, gy = np.meshgrid(np.arange(x0, x1, PASO), np.arange(y0, y1, PASO))
gx, gy = gx.ravel(), gy.ravel()
dentro = shapely.contains_xy(region, gx, gy)
malla = gpd.GeoDataFrame(geometry=gpd.points_from_xy(gx[dentro], gy[dentro]), crs=tabla.crs)
malla = gpd.sjoin(malla, tabla[["ID_Salida", "geometry"]], predicate="within").drop(columns="index_right").reset_index(drop=True)
malla = pd.concat([malla, variables_del_punto(malla)], axis=1).merge(tabla[["ID_Salida"] + DE_CUENCA], on="ID_Salida", how="left")
malla = malla.dropna(subset=VARS_P).reset_index(drop=True)
Zm = malla[VARS_P].astype(float).copy()
Zm[cont] = (Zm[cont] - media) / desv                       # misma estandarización que en el ajuste
malla["prob"] = logit.predict(sm.add_constant(Zm.rename(columns=NOM), has_constant="add"))
malla.to_file(SALIDAS / "binomial_malla_prob.gpkg", driver="GPKG")
print(f"Puntos de la malla: {len(malla)}")

fig, ax = plt.subplots(figsize=(10, 9.5))
mapa_base(ax, zona, alpha=0.5)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
malla.plot(ax=ax, column="prob", cmap="magma_r", markersize=2.2, marker="s", vmin=0, vmax=1, legend=True,
           legend_kwds={"shrink": 0.6, "label": "Probabilidad relativa de evento"})
adornar(ax, f"Probabilidad predicha por la regresión logística (malla de {PASO / 1000:.1f} km)")
plt.tight_layout(); plt.savefig(FIG / "p20_prob_mapa.png", dpi=200, bbox_inches="tight")
""")

md(r"""
**Mi interpretación final:** _¿las zonas de alta probabilidad coinciden con los focos de DBSCAN y con los HH del LISA? ¿Qué agrega el modelo de puntos frente al de áreas?_

**Notas**
- Las ausencias son una muestra: con otra semilla los coeficientes cambian un poco. Vale la pena repetir con 2 o 3 semillas y ver si las conclusiones se mantienen.
- El modelo no incluye dependencia espacial: los residuos de puntos cercanos están correlacionados, y por eso los valores p son algo optimistas (igual que el AUC al azar).
""")

guardar(nb, C, sys.argv[1])
