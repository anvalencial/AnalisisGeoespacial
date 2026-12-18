import sys
from comun_nb import SETUP, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · CAR, heterogeneidad y GWR
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

Completa la Parte III del libro después de SAR (notebook 05):

| Capítulo del libro | Qué pregunta | Aquí |
|---|---|---|
| 12 · Modelos tipo **CAR** | ¿La dependencia espacial está en un efecto aleatorio de cada cuenca? | Poisson con offset + efecto CAR (ICAR, Leroux, BYM) en R: **CARBayes** |
| 13 · **Heterogeneidad** espacial | ¿Los efectos son iguales en toda la zona? | **Regímenes** espaciales (OLS y SAR por región) |
| 14 · **Dependencia y heterogeneidad** | ¿Ambas cosas a la vez? | CAR + efecto aleatorio de región en R: **INLA** |
| 15 · **GWR / MGWR** | ¿Cómo cambia cada efecto de un sitio a otro? | Regresión ponderada geográficamente con `mgwr` |

**Regiones:** las 4 regiones de K-means del análisis de puntos (notebook 03). Cada cuenca se asigna al centro de región más cercano.

**R:** los capítulos 12 y 14 del libro están en R. Este notebook escribe los datos, corre un script de R (`scripts/car_inla.R`) y lee los resultados, así todo queda en un solo lugar. Requiere R 4.6 con `CARBayes` e `INLA` (instalados el 14-dic).

Después de cada resultado hay una celda **Mi interpretación**.
""")

code(SETUP)

code(r"""
import warnings
warnings.filterwarnings("ignore")
import time, subprocess
import statsmodels.api as sm
from libpysal import weights
from esda.moran import Moran
import spreg
from mgwr.sel_bw import Sel_BW
from mgwr.gwr import GWR, MGWR
from matplotlib.patches import Patch
from matplotlib.colors import TwoSlopeNorm

RSCRIPT = r"C:\Program Files\R\R-4.6.1\bin\Rscript.exe"
CARPETA_R = SALIDAS / "car"; CARPETA_R.mkdir(exist_ok=True)

zona = gpd.read_file(GDB, layer="zona_estudio")
tabla = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg")
tabla["log_Vf"] = np.log(tabla["Vf_mediana"])
tabla["log_tasa"] = np.log((tabla["n_mm"] + 1) / tabla["Area_km2"])

# Mismas variables y mismas cuencas que el notebook 05
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]
NOMBRES = {"Pct_conect": "% conectado (IC)", "log_Vf": "log Vf", "Z_media_m": "Elevación", "Integral_Hipsometrica": "Int. hipsométrica",
           "Densidad_Drenaje_Dd": "Dens. drenaje", "Curv_Plano_media": "Curv. en planta", "Lluvia_media_anual_mm": "Lluvia media",
           "Anomalia_lluvia_pct": "Anomalía lluvia", "Dist_falla_km": "Dist. a falla", "Dens_vias": "Dens. vías",
           "Geo_Ignea": "Ígnea", "Geo_Metamorfica": "Metamórfica", "Geo_Volcanica": "Volcánica"}
datos = tabla.dropna(subset=VARS).reset_index(drop=True)
continuas = [v for v in VARS if not v.startswith("Geo_")]
Z = datos[VARS].astype(float).copy()
Z[continuas] = (Z[continuas] - Z[continuas].mean()) / Z[continuas].std()
centroides = gpd.GeoDataFrame(geometry=datos.geometry.representative_point(), crs=datos.crs)
xy = np.column_stack([centroides.geometry.x, centroides.geometry.y])
w = weights.KNN.from_dataframe(centroides, k=6); w.transform = "r"
print(f"{len(datos)} cuencas | {int(datos.n_mm.sum())} eventos")
""")

code(r"""
# Regiones: centro de cada región K-means de los eventos (notebook 03) y cuenca -> centro más cercano
ev = gpd.read_file(SALIDAS / "eventos_clusters.gpkg")
centros = ev.groupby("kmeans").apply(lambda g: pd.Series({"x": g.geometry.x.mean(), "y": g.geometry.y.mean()}))
d2 = ((xy[:, None, :] - centros[["x", "y"]].values[None, :, :]) ** 2).sum(axis=2)
datos["region"] = centros.index.values[d2.argmin(axis=1)]
NOM_REG = {r: f"R{r}" for r in centros.index}
print(datos.groupby("region").agg(cuencas=("n_mm", "size"), eventos=("n_mm", "sum"), tasa_media=("dens_mm", "mean")).round(2))

colores_reg = ["#E4572E", "#2E86AB", "#59A14F", "#9C6ADE"]
fig, ax = plt.subplots(figsize=(8, 8.5))
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="k", lw=0.8)
for r, col in zip(centros.index, colores_reg):
    datos[datos.region == r].plot(ax=ax, color=col, lw=0)
ax.scatter(centros.x, centros.y, marker="X", s=180, c="k", edgecolors="w", zorder=5)
ax.legend(handles=[Patch(color=c, label=f"Región {NOM_REG[r]}") for r, c in zip(centros.index, colores_reg)], loc="lower left")
adornar(ax, "Regiones para los regímenes (K-means de los eventos)")
plt.tight_layout(); plt.savefig(FIG / "c01_regiones.png", dpi=200, bbox_inches="tight")
""")

md(r"""
## 1. Heterogeneidad: regímenes espaciales (cap. 13)
Hasta ahora cada variable tiene **un solo coeficiente** para toda la zona. Un **régimen** permite que cada región tenga sus propios coeficientes (y su propio intercepto):

$$y_i = \alpha_{r(i)} + X_i \beta_{r(i)} + \varepsilon_i$$

La **prueba de Chow** dice si los coeficientes cambian de verdad entre regiones (global y por variable). Se hace con OLS y con SAR (rezago espacial) por regímenes. Respuesta: log tasa, como en el notebook 05.
""")

code(r"""
yv = datos["log_tasa"].values[:, None]
nx = [NOMBRES[v] for v in VARS]
reg = list(datos["region"].map(NOM_REG))
ols_reg = spreg.OLS_Regimes(yv, Z.values, reg, w=w, constant_regi="many", cols2regi="all", regime_err_sep=False,
                            spat_diag=True, name_y="log_tasa", name_x=nx)
sar_reg = spreg.ML_Lag(yv, Z.values, w=w, regimes=reg, method="LU", name_y="log_tasa", name_x=nx)
ols = spreg.OLS(yv, Z.values, w=w, name_y="log_tasa", name_x=nx)
sar = spreg.ML_Lag(yv, Z.values, w=w, method="LU", name_y="log_tasa", name_x=nx)

print(f"Chow global (OLS por regímenes): {ols_reg.chow.joint[0]:.1f}, p = {ols_reg.chow.joint[1]:.2g}")
comp_reg = pd.DataFrame([
    dict(Modelo="OLS", AIC=ols.aic, R2=ols.r2),
    dict(Modelo="OLS por regímenes", AIC=ols_reg.aic, R2=ols_reg.r2),
    dict(Modelo="SAR", AIC=sar.aic, R2=sar.pr2),
    dict(Modelo="SAR por regímenes", AIC=sar_reg.aic, R2=sar_reg.pr2)])
comp_reg
""")

code(r"""
# Chow por variable: ¿qué efectos cambian entre regiones? y coeficientes por región (* = p < 0.05)
chow_var = pd.DataFrame(ols_reg.chow.regi, columns=["Chow", "p"], index=["Intercepto"] + nx)
k = len(nx) + 1
b = np.asarray(ols_reg.betas).ravel(); p = np.array([t[1] for t in ols_reg.t_stat])
regiones = list(dict.fromkeys(reg))
orden = sorted(regiones)
coef_reg = pd.DataFrame({r: [f"{b[j]:+.2f}{'*' if p[j] < 0.05 else ''}" for j in range(i * k, (i + 1) * k)]
                         for i, r in enumerate(ols_reg.regimes_set)}, index=["Intercepto"] + nx)
pd.concat([coef_reg, chow_var.round(3)], axis=1)
""")

code(r"""
# Gráfica: coeficiente de cada variable continua en cada región (relleno = p < 0.05)
fig, ax = plt.subplots(figsize=(10, 6.5))
cont_n = [NOMBRES[v] for v in continuas]
for i, (r, col) in enumerate(zip(ols_reg.regimes_set, colores_reg)):
    bi = b[i * k + 1: (i + 1) * k][:len(cont_n)]
    pi = p[i * k + 1: (i + 1) * k][:len(cont_n)]
    yy = np.arange(len(cont_n)) + (i - 1.5) * 0.18
    ax.scatter(bi, yy, s=40, c=np.where(pi < 0.05, col, "white"), edgecolors=col, label=f"Región {r}", zorder=3)
ax.axvline(0, c="k", lw=0.8)
ax.set_yticks(range(len(cont_n))); ax.set_yticklabels(cont_n)
for j, nombre in enumerate(cont_n):
    if chow_var.loc[nombre, "p"] < 0.05:
        ax.text(ax.get_xlim()[1], j, "  Chow*", va="center", fontsize=8, color="#A8442A")
from matplotlib.lines import Line2D
manos = [Line2D([], [], marker="o", ls="", color=c, label=f"Región {r}") for r, c in zip(ols_reg.regimes_set, colores_reg)]
manos.append(Line2D([], [], marker="o", ls="", mfc="white", mec="0.4", label="vacío = no significativo"))
ax.set_xlabel("Coeficiente (log tasa por +1 desv.)"); ax.legend(handles=manos, loc="lower right", fontsize=8)
ax.set_title("Regímenes: el efecto de cada variable por región (Chow* = cambia entre regiones)", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "c02_regimenes.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿los efectos cambian entre regiones? ¿Cuáles sí y cuáles no? ¿Mejora el AIC al permitir regímenes?_")

md(r"""
## 2. GWR y MGWR (cap. 15)
Los regímenes cortan la zona en 4 pedazos fijos. La **GWR** deja que los coeficientes cambien **de forma continua**: en cada cuenca ajusta una regresión con sus vecinas, pesadas por distancia (kernel bicuadrado adaptativo). El **ancho de banda** (cuántas vecinas) se elige minimizando el AICc.

La **MGWR** permite un ancho de banda distinto para cada variable: algunas actúan a escala regional (ancho grande) y otras a escala local (ancho pequeño).

Solo se usan las variables **continuas** y sin la densidad de vías: las dummies de geología y las vías (cero en el 84 % de las cuencas) hacen singular la regresión local donde no varían.

**MGWR:** con 2384 cuencas cada iteración tarda ~2.5 min y puede necesitar decenas: está apagada (`CORRER_MGWR = False`). Si la quieres, déjala corriendo una noche.
""")

code(r"""
CORRER_MGWR = False          # True = también la MGWR (horas)
VARS_GWR = [v for v in continuas if v != "Dens_vias"]
cont_z = Z[VARS_GWR].values
yg = (yv - yv.mean()) / yv.std()
coords = [tuple(c) for c in xy]

t = time.time()
sel = Sel_BW(coords, yg, cont_z, kernel="bisquare", fixed=False)
bw = sel.search(bw_min=100)
gwr = GWR(coords, yg, cont_z, bw, kernel="bisquare", fixed=False).fit()
ols_g = sm.OLS(yg, sm.add_constant(cont_z)).fit()
print(f"GWR: ancho de banda = {bw:.0f} vecinas | AICc {gwr.aicc:,.0f} vs OLS {ols_g.aic:,.0f} | R² {gwr.R2:.3f} vs {ols_g.rsquared:.3f} | {time.time() - t:.0f} s")
mg = None
if CORRER_MGWR:
    t = time.time()
    sel_m = Sel_BW(coords, yg, cont_z, multi=True, kernel="bisquare", fixed=False)
    sel_m.search(multi_bw_min=[100])
    mg = MGWR(coords, yg, cont_z, sel_m, kernel="bisquare", fixed=False).fit()
    print(f"MGWR: AICc {mg.aicc:,.0f} | R² {mg.R2:.3f} | {time.time() - t:.0f} s")
    print(pd.Series(mg.bws, index=["Intercepto"] + [NOMBRES[v] for v in VARS_GWR], name="ancho de banda (vecinas)").astype(int).to_string())
""")

code(r"""
# Mapas de coeficientes locales (en gris: no significativos, corregido por pruebas múltiples)
res = mg if mg is not None else gwr
nombre_m = "MGWR" if mg is not None else "GWR"
filt = res.filter_tvals()
MAPEAR = ["Pct_conect", "log_Vf", "Lluvia_media_anual_mm", "Z_media_m"]
fig, axs = plt.subplots(1, 5, figsize=(28, 7.5))
for a, v, letra in zip(axs[:4], MAPEAR, "ABCD"):
    j = VARS_GWR.index(v) + 1
    bl = res.params[:, j]; sig = filt[:, j] != 0
    lim = np.nanpercentile(np.abs(bl), 98)
    mapa_base(a, zona, alpha=0.4)
    zona.boundary.plot(ax=a, color="k", lw=0.6)
    datos[~sig].plot(ax=a, color="#d9d9d9", lw=0)
    norma = TwoSlopeNorm(0, -lim, lim)
    if sig.any():
        datos[sig].assign(b=bl[sig]).plot(ax=a, column="b", cmap="RdBu_r", norm=norma, lw=0)
    else:
        a.text(0.45, 0.5, "Ningún coeficiente local\nsignificativo", transform=a.transAxes, ha="center", fontsize=11,
               bbox=dict(fc="white", ec="0.6"))
    plt.colorbar(plt.cm.ScalarMappable(norm=norma, cmap="RdBu_r"), ax=a, shrink=0.55)   # misma barra en todos los paneles
    adornar(a, f"{NOMBRES[v]}", letra)
mapa_base(axs[4], zona, alpha=0.4)
zona.boundary.plot(ax=axs[4], color="k", lw=0.6)
datos.assign(r2=res.localR2.ravel() if hasattr(res, "localR2") else gwr.localR2.ravel()).plot(
    ax=axs[4], column="r2", cmap="viridis", lw=0, legend=True, legend_kwds={"shrink": 0.55})
adornar(axs[4], "R² local (GWR)", "E")
plt.suptitle(f"{nombre_m}: coeficientes locales (gris = no significativo)", fontsize=15, fontweight="bold", y=0.93)
plt.tight_layout(); plt.savefig(FIG / "c03_gwr.png", dpi=200, bbox_inches="tight")

resid_g = np.asarray(res.resid_response).ravel()
mi = Moran(resid_g, w, permutations=999)
print(f"Moran de los residuos de la {nombre_m}: I = {mi.I:.3f}, p = {mi.p_sim:.3f}")
""")

md("**Mi interpretación:** _¿en qué zonas el IC tiene más efecto? ¿El efecto de log Vf es negativo en toda la zona? ¿Qué variables actúan a escala regional y cuáles a escala local (MGWR)?_")

md(r"""
## 3. Modelos CAR (cap. 12) y CAR + región (cap. 14), en R
Los modelos CAR ponen la dependencia espacial en un **efecto aleatorio** φᵢ de cada cuenca, que depende de sus vecinas:

$$n_i \sim \text{Poisson}(\mu_i), \quad \log \mu_i = \log(\text{área}_i) + X_i\beta + \phi_i, \qquad \phi_i \mid \phi_{-i} \sim N\left(\frac{\rho \sum_j w_{ij}\phi_j}{\rho \sum_j w_{ij} + 1 - \rho}, \frac{\tau^2}{\rho \sum_j w_{ij} + 1 - \rho}\right)$$

- **ICAR** (ρ = 1): φ es un promedio de las vecinas; solo dependencia espacial.
- **Leroux** (ρ entre 0 y 1): mezcla dependencia espacial y variación independiente. ρ cerca de 1 = casi todo es espacial.
- **BYM**: suma de un efecto espacial (ICAR) y uno independiente.
- **Cap. 14:** el mismo CAR + un efecto aleatorio de **región** (como `f(cuenca, model="iid")` en el libro).

A diferencia de SAR/SDM (notebook 05), aquí la respuesta es el **conteo** con su offset, como en la binomial negativa: el efecto aleatorio absorbe la sobredispersión y la dependencia. Se comparan con el **DIC** y el **WAIC** (menor = mejor).

La matriz W es binaria y **simétrica** (CAR lo exige): KNN-6 simetrizada (i y j son vecinas si alguna es de las 6 más cercanas de la otra).

**MCMC (CARBayes):** el libro usa 300 000 iteraciones; aquí `BURNIN`, `N_SAMPLE` y `THIN` más cortos para que corra en minutos. Revisa la convergencia (Geweke entre −2 y 2). INLA no usa MCMC: es rápido y determinista.
""")

code(r"""
BURNIN, N_SAMPLE, THIN = 10_000, 40_000, 15
wb = weights.KNN.from_dataframe(centroides, k=6)
vec_sym = {i: set(v) for i, v in wb.neighbors.items()}
for i, v in wb.neighbors.items():
    for j in v:
        vec_sym[j].add(i)                       # si j es vecina de i, i también es vecina de j
wsym = weights.W({i: sorted(v) for i, v in vec_sym.items()}, silence_warnings=True)
pares = pd.DataFrame([(i + 1, j + 1) for i, vec in wsym.neighbors.items() for j in vec], columns=["i", "j"])
print(f"W simétrica: {wsym.mean_neighbors:.1f} vecinas en promedio (mín {wsym.min_neighbors}, máx {wsym.max_neighbors})")

exportar = Z.copy()
exportar["n_mm"] = datos["n_mm"].astype(int).values
exportar["Area_km2"] = datos["Area_km2"].values
exportar["region"] = datos["region"].values + 1
exportar.to_csv(CARPETA_R / "car_datos.csv", index=False)
pares.to_csv(CARPETA_R / "car_vecinos.csv", index=False)
(CARPETA_R / "car_vars.txt").write_text("\n".join(VARS))

t = time.time()
r = subprocess.run([RSCRIPT, r"D:\Maestria\Avance2\scripts\car_inla.R", str(CARPETA_R), str(BURNIN), str(N_SAMPLE), str(THIN)],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
print(r.stdout[-3000:]); print(r.stderr[-1500:] if r.returncode else "")
print(f"R terminó en {time.time() - t:.0f} s (código {r.returncode})")
""")

code(r"""
ajuste = pd.read_csv(CARPETA_R / "car_ajuste.csv")
ajuste
""")

code(r"""
# Coeficientes como razón de tasas (RR = exp(β), media posterior e intervalo de credibilidad del 95 %)
coefs = pd.read_csv(CARPETA_R / "car_coeficientes.csv")
coefs = coefs[coefs.variable.isin(VARS)].copy()
coefs["Variable"] = coefs.variable.map(NOMBRES)
tabla_rr = coefs.pivot(index="Variable", columns="modelo", values="RR").loc[[NOMBRES[v] for v in VARS]]
tabla_rr.round(2)
""")

code(r"""
# Efecto espacial φ de cada cuenca (media posterior) y residuos: ¿queda autocorrelación?
efectos = pd.read_csv(CARPETA_R / "car_efectos.csv")
mods_mapa = [m for m in ["Leroux", "BYM", "INLA besag + región"] if m in efectos.columns]
yc = datos["n_mm"].values
filas = []
for m in [c for c in pd.read_csv(CARPETA_R / "car_ajustados.csv").columns]:
    mu = pd.read_csv(CARPETA_R / "car_ajustados.csv")[m].values
    rp = (yc - mu) / np.sqrt(mu)
    mi = Moran(rp, w, permutations=999)
    filas.append(dict(modelo=m, Moran_residuos=mi.I, p=mi.p_sim))
moran_car = pd.DataFrame(filas)
ajuste.merge(moran_car, on="modelo", how="left").to_csv(SALIDAS / "car_comparacion.csv", index=False)

fig, axs = plt.subplots(1, len(mods_mapa), figsize=(8 * len(mods_mapa), 8.5))
axs = np.atleast_1d(axs)
for a, m, letra in zip(axs, mods_mapa, "ABC"):
    lim = np.nanpercentile(np.abs(efectos[m]), 98)
    mapa_base(a, zona, alpha=0.4)
    zona.boundary.plot(ax=a, color="k", lw=0.6)
    datos.assign(phi=efectos[m].values).plot(ax=a, column="phi", cmap="PuOr_r", norm=TwoSlopeNorm(0, -lim, lim), lw=0,
                                              legend=True, legend_kwds={"shrink": 0.55, "label": "φ (log de la tasa)"})
    adornar(a, f"Efecto espacial φ: {m}", letra)
plt.tight_layout(); plt.savefig(FIG / "c04_car_efecto.png", dpi=200, bbox_inches="tight")
moran_car.round(3)
""")

md(r"""
**Mi interpretación:** _¿qué modelo CAR gana por DIC/WAIC? ¿Cuánto vale ρ en el Leroux (casi todo espacial o no)? ¿Siguen siendo importantes el IC y log Vf con el efecto espacial? ¿Dónde φ es positivo (más eventos de los que explican las variables)? ¿Agrega algo el efecto de región?_

**Notas para comparar con SAR/SDM**
- SAR/SDM (notebook 05) modelan la log tasa con la dependencia en la **respuesta**; CAR modela el **conteo** con la dependencia en un **efecto aleatorio**. Los AIC de SAR y los DIC de CAR no se comparan entre sí.
- Los RR del CAR se comparan con los IRR de la binomial negativa (notebook 05): misma escala.
""")

guardar(nb, C, sys.argv[1])
