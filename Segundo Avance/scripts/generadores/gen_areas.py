import sys
from comun_nb import SETUP, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Análisis de áreas
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

**Unidades:** 2 444 cuencas conectadas y torrenciales. **Respuesta:** número de movimientos en masa por cuenca (`n_mm`), con el área como exposición. Tabla armada en `04_tabla_cuencas.ipynb`.

Sigue la Parte III del libro hasta los modelos SAR:
1. Visualización de datos discretos (coropletas)
2. Selección de variables (colinealidad)
3. Modelo lineal generalizado: Poisson y binomial negativa
4. Matriz espacial: K vecinos más cercanos y banda de distancia
5. Cluster espacial: Moran global y LISA
6. Regresión espacial: OLS, SAR (lag) y SEM (error)
7. Comparación de modelos

Después de cada resultado hay una celda **Mi interpretación**.
""")

code(SETUP)

code(r"""
import warnings
warnings.filterwarnings("ignore")
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from libpysal import weights
from esda.moran import Moran, Moran_Local
import spreg
from matplotlib.patches import Patch

zona = gpd.read_file(GDB, layer="zona_estudio")
tabla = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg")
tabla["log_Vf"] = np.log(tabla["Vf_mediana"])
tabla["log_tasa"] = np.log((tabla["n_mm"] + 1) / tabla["Area_km2"])   # respuesta continua para OLS/SAR/SEM
print(f"{len(tabla)} cuencas | {int(tabla.n_mm.sum())} eventos | media {tabla.n_mm.mean():.2f}, varianza {tabla.n_mm.var():.2f}")
""")

md(r"""
## 1. Visualización de datos discretos (coropletas)
Un mapa de coropletas cambia mucho según **cómo se clasifican los valores**. Se comparan tres esquemas para la densidad de eventos:
- **Intervalos iguales:** cortes a la misma distancia. Con datos muy asimétricos, casi todas las cuencas caen en la primera clase.
- **Cuantiles:** el mismo número de cuencas por clase. Siempre "se ve algo", pero clases muy distintas pueden tener valores casi iguales.
- **Cortes naturales (Fisher–Jenks):** minimiza la variación dentro de cada clase. Suele ser el más honesto con datos asimétricos.
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(19, 8))
for a, (esquema, tit), letra in zip(ax, [("EqualInterval", "Intervalos iguales"), ("Quantiles", "Cuantiles"),
                                         ("FisherJenks", "Cortes naturales")], ["A", "B", "C"]):
    mapa_base(a, zona)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    tabla.plot(ax=a, column="dens_mm", cmap="YlOrRd", scheme=esquema, k=5, legend=True, lw=0,
               legend_kwds={"loc": "lower left", "title": "Eventos/km²", "fmt": "{:.2f}"})
    adornar(a, tit, letra)
plt.suptitle("Densidad de movimientos en masa por cuenca según el esquema de clasificación", fontsize=14, fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "a02_coropletas.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿cuál esquema usarías en la presentación y por qué? ¿Qué patrón regional ves?_")

md(r"""
## 2. Selección de variables
Varias variables miden casi lo mismo (por ejemplo, la pendiente y el % conectado tienen correlación de 0.91). Si entran juntas, el modelo no puede separar sus efectos: los coeficientes se vuelven inestables y hasta cambian de signo. Se revisa con:
- la **matriz de correlación** entre candidatas, y
- el **VIF** (factor de inflación de varianza): por debajo de 5 está bien.

**Decisión por defecto:** se usa el **% conectado (IC)** en lugar de la pendiente, porque la conectividad es la variable de la tesis. Si prefieres la pendiente, cámbiala en `VARS`. Para el valle se usa **log Vf**: Vf tiene una cola muy larga y el logaritmo la acerca a una distribución simétrica.
""")

code(r"""
CANDIDATAS = ["Pend_media_grados", "Pct_conect", "log_Vf", "Prof_Valle_mediana_m", "Pend_Flancos_mediana",
              "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
              "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias"]
corr = tabla[CANDIDATAS].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(CANDIDATAS))); ax.set_xticklabels(CANDIDATAS, rotation=90, fontsize=8)
ax.set_yticks(range(len(CANDIDATAS))); ax.set_yticklabels(CANDIDATAS, fontsize=8)
for i in range(len(CANDIDATAS)):
    for j in range(len(CANDIDATAS)):
        ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6,
                color="white" if abs(corr.iloc[i, j]) > 0.6 else "black")
plt.colorbar(im, ax=ax, shrink=0.7, label="Correlación de Spearman")
ax.set_title("Correlación entre variables candidatas", fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "a03_correlacion_variables.png", dpi=200, bbox_inches="tight")
""")

code(r"""
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias",
        "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]
NOMBRES = {"Pct_conect": "% conectado (IC)", "Pend_media_grados": "Pendiente", "log_Vf": "log Vf",
           "Z_media_m": "Elevación", "Integral_Hipsometrica": "Int. hipsométrica", "Densidad_Drenaje_Dd": "Dens. drenaje",
           "Curv_Plano_media": "Curv. en planta", "Lluvia_media_anual_mm": "Lluvia media", "Anomalia_lluvia_pct": "Anomalía lluvia",
           "Dist_falla_km": "Dist. a falla", "Dens_vias": "Dens. vías", "Geo_Ignea": "Ígnea", "Geo_Metamorfica": "Metamórfica",
           "Geo_Volcanica": "Volcánica", "Prof_Valle_mediana_m": "Prof. valle", "Pend_Flancos_mediana": "Pend. flancos"}

# Un modelo no acepta vacíos: se quitan las cuencas sin dato en alguna variable elegida
datos = tabla.dropna(subset=VARS).reset_index(drop=True)
print(f"Cuencas usadas: {len(datos)} (se quitan {len(tabla) - len(datos)} sin dato del valle)")

# Las variables continuas se estandarizan (media 0, desv. 1) para comparar coeficientes; las dummies quedan 0/1
continuas = [v for v in VARS if not v.startswith("Geo_")]
Z = datos[VARS].astype(float).copy()
Z[continuas] = (Z[continuas] - Z[continuas].mean()) / Z[continuas].std()
nx = [NOMBRES[v] for v in VARS]
vif = pd.Series([variance_inflation_factor(sm.add_constant(Z).values, i + 1) for i in range(len(VARS))], index=nx)
vif.round(2).to_frame("VIF").T
""")

md("**Mi interpretación:** _¿qué variables están muy correlacionadas entre sí? ¿Estás de acuerdo con usar el IC en lugar de la pendiente?_")

md(r"""
### Mapas de las variables del modelo
Antes de modelar conviene **ver** cada variable: si tiene un patrón regional (por ejemplo, la lluvia aumenta hacia un lado de la zona), parte de la autocorrelación de los eventos puede venir de ahí. Se usan cuantiles para que todas las variables se lean igual. La geología se muestra como grupo dominante.
""")

code(r"""
MAPAS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
         "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_dominante"]
NOMBRES_MAPA = {"Pct_conect": "% conectado (IC)", "log_Vf": "log Vf", "Z_media_m": "Elevación media (m)",
                "Integral_Hipsometrica": "Integral hipsométrica", "Densidad_Drenaje_Dd": "Densidad de drenaje",
                "Curv_Plano_media": "Curvatura en planta", "Lluvia_media_anual_mm": "Lluvia media anual (mm)",
                "Anomalia_lluvia_pct": "Anomalía de lluvia (%)", "Dist_falla_km": "Distancia a falla (km)",
                "Dens_vias": "Densidad de vías", "Geo_dominante": "Geología dominante"}
colores_geo = {"Sedimentaria": "#E8D9A8", "Ignea": "#D9786B", "Metamorfica": "#8E7CC3", "Volcanica": "#6AA6A0"}
fig, axs = plt.subplots(3, 4, figsize=(22, 17))
for a, v, letra in zip(axs.ravel(), MAPAS, "ABCDEFGHIJK"):
    mapa_base(a, zona, alpha=0.5)
    zona.boundary.plot(ax=a, color="k", lw=0.6)
    if v == "Geo_dominante":
        tabla.plot(ax=a, color=tabla[v].map(colores_geo).fillna("#cccccc"), lw=0)
        a.legend(handles=[Patch(color=c, label=g) for g, c in colores_geo.items()], loc="lower left", fontsize=7)
    else:
        tabla.plot(ax=a, column=v, cmap="viridis", scheme="Quantiles", k=5, legend=True, lw=0,
                   missing_kwds={"color": "#dddddd"},
                   legend_kwds={"loc": "lower left", "fmt": "{:.2f}" if tabla[v].abs().max() < 10 else "{:.0f}", "fontsize": 7})
    adornar(a, NOMBRES_MAPA[v], letra)
axs.ravel()[-1].set_axis_off()
plt.suptitle("Variables explicativas por cuenca (cuantiles)", fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout(); plt.savefig(FIG / "a07_variables.png", dpi=150, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué variables tienen un patrón regional claro? ¿Alguna se parece al mapa de densidad de eventos?_")

md(r"""
## 3. Modelo lineal generalizado (GLM)
El número de eventos es un **conteo** (0, 1, 2…), así que no sirve una regresión lineal común. Se usa un GLM con enlace logarítmico:

$$\log E[n_i] = \log(\text{área}_i) + \beta_0 + \beta_1 x_{1i} + \dots$$

El término log(área) es el **offset**: hace que el modelo explique la **tasa** (eventos por km²), no el total.

- **Poisson:** supone varianza = media.
- **Binomial negativa:** agrega un parámetro α de sobredispersión (varianza = media + α·media²). Con tantas cuencas en 0 y algunas con más de 100 eventos, se espera que gane.

Los coeficientes se leen como **IRR = exp(β)**: cuántas veces cambia la tasa de eventos cuando la variable sube una desviación estándar (o, en la geología, frente a la sedimentaria).
""")

code(r"""
X = sm.add_constant(Z.rename(columns=NOMBRES))
offset = np.log(datos["Area_km2"])
y = datos["n_mm"]

poisson = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
# La binomial negativa arranca desde la solución de Poisson: con conteos extremos ayuda a que converja
binneg = sm.NegativeBinomial(y, X, offset=offset).fit(start_params=np.append(poisson.params.values, 1.0), maxiter=2000, disp=0)

print(f"Poisson: AIC = {poisson.aic:,.0f} | dispersión (Pearson χ²/gl) = {poisson.pearson_chi2 / poisson.df_resid:.1f}  (1 = sin sobredispersión)")
print(f"Binomial negativa: AIC = {binneg.aic:,.0f} | α = {binneg.params['alpha']:.2f} | pseudo-R² de McFadden = {binneg.prsquared:.3f}")

datos["pred_nb"] = binneg.predict(X, offset=offset)
res_nb = (y - datos.pred_nb) / np.sqrt(datos.pred_nb + binneg.params["alpha"] * datos.pred_nb ** 2)   # residuos de Pearson
datos["res_nb"] = res_nb

coef = pd.DataFrame({"β": binneg.params, "IRR": np.exp(binneg.params),
                     "IC95 inf": np.exp(binneg.conf_int()[0]), "IC95 sup": np.exp(binneg.conf_int()[1]),
                     "p": binneg.pvalues}).drop("alpha")
coef.round(3)
""")

code(r"""
c = coef.drop("const").sort_values("IRR")
fig, ax = plt.subplots(figsize=(8, 6))
sig = c["p"] < 0.05
ax.errorbar(c["IRR"], range(len(c)), xerr=[c["IRR"] - c["IC95 inf"], c["IC95 sup"] - c["IRR"]], fmt="none", ecolor="0.6", capsize=3)
ax.scatter(c["IRR"], range(len(c)), c=np.where(sig, "#993C1D", "white"), edgecolors="#993C1D", zorder=3, s=40)
ax.axvline(1, c="k", lw=0.8, ls="--")
ax.set_yticks(range(len(c))); ax.set_yticklabels(c.index)
ax.set_xscale("log"); ax.set_xlabel("IRR (escala log): >1 aumenta la tasa de eventos, <1 la disminuye")
ax.set_title("Binomial negativa: efecto de cada variable (relleno = p < 0.05)", fontweight="bold")
plt.tight_layout(); plt.savefig(FIG / "a04_binomial_negativa.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿cuál modelo gana y por qué? ¿Qué variables aumentan la tasa de eventos y cuánto? ¿El IC y log Vf van en la dirección que esperabas?_")

md(r"""
## 4. Matriz espacial
Define **quién es vecino de quién**. Tus cuencas están fragmentadas (muchas no se tocan), así que la contigüidad Queen deja cientos de cuencas sin vecinas. Se usan dos alternativas, como decidiste:
- **K vecinos más cercanos (KNN, k = 6):** cada cuenca tiene exactamente 6 vecinas, las más cercanas.
- **Banda de distancia (8 km):** son vecinas todas las cuencas cuyos centroides están a menos de 8 km. Las pocas que quedan aisladas se conectan con su vecina más cercana.

Las dos se **estandarizan por filas**: los pesos de cada cuenca suman 1, así el "rezago espacial" es el promedio de sus vecinas.
""")

code(r"""
K_VECINOS = 6
BANDA_M = 8_000
centroides = gpd.GeoDataFrame(geometry=datos.geometry.representative_point(), crs=datos.crs)

w_knn = weights.KNN.from_dataframe(centroides, k=K_VECINOS)
w_banda = weights.DistanceBand.from_dataframe(centroides, threshold=BANDA_M, binary=True, silence_warnings=True)
islas = len(w_banda.islands)
if islas:
    w_banda = weights.attach_islands(w_banda, weights.KNN.from_dataframe(centroides, k=1))
W = {"KNN (k = 6)": w_knn, "Banda 8 km": w_banda}
for nombre, w in W.items():
    w.transform = "r"
    print(f"{nombre:12s} vecinas: media {w.mean_neighbors:.1f}, mín {w.min_neighbors}, máx {w.max_neighbors} | componentes {w.n_components}")
print(f"(En la banda, {islas} cuencas aisladas se unieron a su vecina más cercana)")
""")

code(r"""
from matplotlib.collections import LineCollection

fig, ax = plt.subplots(1, 2, figsize=(15, 8))
pts = np.column_stack([centroides.geometry.x, centroides.geometry.y])
for a, (nombre, w), letra in zip(ax, W.items(), ["A", "B"]):
    mapa_base(a, zona)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    datos.plot(ax=a, color="#9FE1CB", alpha=0.5, lw=0)
    enlaces = [(pts[i], pts[j]) for i, vec in w.neighbors.items() for j in vec if i < j or i not in w.neighbors.get(j, [])]
    a.add_collection(LineCollection(enlaces, colors="#085041", linewidths=0.25))
    a.scatter(pts[:, 0], pts[:, 1], s=0.5, c="#085041")
    adornar(a, f"{nombre}: {w.mean_neighbors:.1f} vecinas en promedio", letra)
plt.tight_layout(); plt.savefig(FIG / "a05_matrices.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿en qué se diferencian las dos matrices? ¿Cuál te parece más razonable para cuencas de unos 6 km²?_")

md(r"""
## 5. Cluster espacial: Moran y LISA
**Moran global (I):** ¿las cuencas con mucha densidad de eventos tienden a estar junto a otras con mucha densidad? I > 0 indica agrupamiento, I ≈ 0 aleatorio. La significancia se calcula con 999 permutaciones.

**LISA (Moran local):** identifica **dónde** están los agrupamientos:
- **HH:** cuenca alta rodeada de altas (focos)
- **LL:** cuenca baja rodeada de bajas
- **HL / LH:** atípicos (alta rodeada de bajas, o al revés)

Se usa log((n+1)/área) para que unas pocas cuencas extremas no dominen el índice. Se calcula con las dos matrices para ver si el resultado depende de la definición de vecinos.
""")

code(r"""
yv = datos["log_tasa"].values
filas, lisas = [], {}
for nombre, w in W.items():
    mi = Moran(yv, w, permutations=999)
    filas.append(dict(Matriz=nombre, I=mi.I, E_I=mi.EI, z=mi.z_sim, p=mi.p_sim))
    lisa = Moran_Local(yv, w, permutations=999, seed=42)
    lisas[nombre] = np.where(lisa.p_sim < 0.05, pd.Series(lisa.q).map({1: "HH", 2: "LH", 3: "LL", 4: "HL"}), "No signif.")
pd.DataFrame(filas).round(4)
""")

code(r"""
w = W["KNN (k = 6)"]
yz = (yv - yv.mean()) / yv.std()
rezago = weights.lag_spatial(w, yz)
colores = {"HH": "#d7191c", "LL": "#2c7bb6", "LH": "#abd9e9", "HL": "#fdae61", "No signif.": "#eeeeee"}

fig, ax = plt.subplots(1, 3, figsize=(20, 7.5), gridspec_kw={"width_ratios": [0.9, 1, 1]})
lis_knn = lisas["KNN (k = 6)"]
for lab, col in colores.items():
    sel = lis_knn == lab
    ax[0].scatter(yz[sel], rezago[sel], s=6, c=col if lab != "No signif." else "0.7", label=lab)
b = np.polyfit(yz, rezago, 1); xx = np.linspace(yz.min(), yz.max(), 2)
ax[0].plot(xx, np.polyval(b, xx), color="k", lw=1.5)
ax[0].axhline(0, c="k", lw=0.5); ax[0].axvline(0, c="k", lw=0.5)
for txt, (px, py) in {"HH": (0.95, 0.95), "LL": (0.05, 0.05), "LH": (0.05, 0.95), "HL": (0.95, 0.05)}.items():
    ax[0].text(px, py, txt, transform=ax[0].transAxes, ha="right" if px > 0.5 else "left",
               va="top" if py > 0.5 else "bottom", fontsize=12, fontweight="bold", color=colores[txt])
ax[0].set_xlabel("log tasa de la cuenca (estandarizada)"); ax[0].set_ylabel("Promedio de sus vecinas")
ax[0].set_title(f"A. Diagrama de Moran (KNN), I = {filas[0]['I']:.3f}", loc="left")
ax[0].spines[["top", "right"]].set_visible(False)
for a, (nombre, etiquetas), letra in zip(ax[1:], lisas.items(), ["B", "C"]):
    mapa_base(a, zona)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    for lab, col in colores.items():
        sub = datos[etiquetas == lab]
        if len(sub): sub.plot(ax=a, color=col, lw=0, alpha=0.5 if lab == "No signif." else 1)
    a.legend(handles=[Patch(color=col, label=f"{lab} ({(etiquetas == lab).sum()})") for lab, col in colores.items()],
             loc="lower left", title="LISA (p < 0.05)")
    adornar(a, f"LISA, {nombre}", letra)
plt.tight_layout(); plt.savefig(FIG / "a06_moran_lisa.png", dpi=200, bbox_inches="tight")
datos["LISA_knn"] = lisas["KNN (k = 6)"]
""")

code(r"""
# ¿Los residuos de la binomial negativa siguen agrupados? Si sí, las variables no explican toda la estructura espacial
for nombre, w in W.items():
    m = Moran(datos["res_nb"].values, w, permutations=999)
    print(f"Moran de los residuos de la binomial negativa ({nombre}): I = {m.I:.3f}, p = {m.p_sim:.3f}")
""")

md("**Mi interpretación:** _¿hay autocorrelación espacial? ¿Dónde están los focos HH? ¿Cambia mucho con la matriz? ¿Qué significa que los residuos sigan agrupados?_")

md(r"""
## 6. Regresión espacial: OLS, SAR y SEM
Los modelos de `spreg` son lineales (gaussianos), así que se usa la respuesta continua log((n+1)/área).

1. **OLS:** regresión sin estructura espacial. Sus **pruebas LM** indican qué tipo de dependencia falta:
   - LM lag significativo → falta un **rezago de la respuesta** → modelo SAR.
   - LM error significativo → la dependencia está en el **error** → modelo SEM.
   - Si los dos lo son, se miran las versiones **robustas**: gana la que siga significativa (o la de mayor valor).
2. **SAR (lag):** y = ρWy + Xβ + ε. La tasa de una cuenca depende de la de sus vecinas (ρ). Interpretación: efecto de "contagio" o de un proceso compartido entre cuencas vecinas.
3. **SEM (error):** y = Xβ + u, con u = λWu + ε. Las vecinas comparten factores **no medidos** (por ejemplo, una tormenta que no captura CHIRPS).
""")

code(r"""
Xv = Z.values
modelos, coefs = [], {}
for nombre, w in W.items():
    ols = spreg.OLS(yv[:, None], Xv, w=w, spat_diag=True, moran=True, name_y="log_tasa", name_x=nx)
    sar = spreg.ML_Lag(yv[:, None], Xv, w=w, method="LU", name_y="log_tasa", name_x=nx)
    sem = spreg.ML_Error(yv[:, None], Xv, w=w, method="LU", name_y="log_tasa", name_x=nx)
    print(f"{nombre}: LM lag = {ols.lm_lag[0]:.1f} (p = {ols.lm_lag[1]:.2g}), LM error = {ols.lm_error[0]:.1f} (p = {ols.lm_error[1]:.2g}) | "
          f"robustos: lag = {ols.rlm_lag[0]:.1f} (p = {ols.rlm_lag[1]:.2g}), error = {ols.rlm_error[0]:.1f} (p = {ols.rlm_error[1]:.2g})")
    for nom_m, m, resid, r2, par in [("OLS", ols, ols.u, ols.r2, None),
                                     ("SAR", sar, sar.u, sar.pr2, f"ρ = {sar.rho:.3f}"),
                                     ("SEM", sem, sem.e_filtered, sem.pr2, f"λ = {sem.lam:.3f}")]:
        mr = Moran(np.asarray(resid).ravel(), w, permutations=999)
        modelos.append(dict(Matriz=nombre, Modelo=nom_m, R2=r2, AIC=m.aic, Parametro_espacial=par, Moran_residuos=mr.I, p_Moran=mr.p_sim))
        est = m.z_stat if hasattr(m, "z_stat") else m.t_stat
        b = np.asarray(m.betas).ravel()[1:len(nx) + 1]
        p = np.array([t[1] for t in est[1:len(nx) + 1]])
        coefs[(nombre, nom_m)] = [f"{bi:+.3f}{'*' if pi < 0.05 else ''}" for bi, pi in zip(b, p)]
    if nombre == "KNN (k = 6)":
        sar_knn, w_sar = sar, w
tabla_modelos = pd.DataFrame(modelos)
tabla_modelos.round(3)
""")

code(r"""
# Coeficientes de cada modelo (* = p < 0.05)
pd.DataFrame(coefs, index=nx)
""")

md(r"""
**Cómo leer los coeficientes del SAR.** En el SAR un cambio en una cuenca afecta también a sus vecinas a través de ρ, así que β no es el efecto completo. Se descompone en:
- **Directo:** efecto en la propia cuenca.
- **Indirecto (derrame):** efecto que llega a la cuenca desde los cambios en sus vecinas.
- **Total** = directo + indirecto = β / (1 − ρ).
""")

code(r"""
rho = sar_knn.rho
b = np.asarray(sar_knn.betas).ravel()[1:len(nx) + 1]
Wd = w_sar.full()[0]
S = np.linalg.inv(np.eye(len(Wd)) - rho * Wd)
directo = b * np.mean(np.diag(S))
total = b / (1 - rho)
impactos = pd.DataFrame({"β": b, "Directo": directo, "Indirecto": total - directo, "Total": total}, index=nx)
print(f"SAR con KNN: ρ = {rho:.3f}")
impactos.round(3)
""")

md("**Mi interpretación:** _¿qué dicen las pruebas LM: SAR o SEM? ¿Cuánto mejora el R² frente a OLS? ¿Los residuos del modelo espacial ya no están agrupados? ¿Qué variables siguen siendo significativas?_")

md(r"""
## 6b. La familia completa de modelos espaciales (con KNN)
SAR y SEM son dos casos de una familia más grande. La diferencia está en **qué parte se "contagia" entre vecinas**:

| Modelo | Ecuación | Qué supone |
|---|---|---|
| **SLX** | y = Xβ + WXθ + ε | Las **variables de las vecinas** influyen (por ejemplo, la lluvia o la geología de la cuenca de al lado). Sin rezago de y. |
| **SAR** | y = ρWy + Xβ + ε | La **respuesta de las vecinas** influye (contagio o proceso compartido). |
| **SEM** | y = Xβ + u, u = λWu + ε | Las vecinas comparten **factores no medidos**. |
| **SDM** (Durbin) | y = ρWy + Xβ + WXθ + ε | SAR + SLX: respuesta y variables de las vecinas. |
| **SDEM** (Durbin del error) | y = Xβ + WXθ + u, u = λWu + ε | SLX + SEM. |
| **SAC** | y = ρWy + Xβ + u, u = λWu + ε | SAR + SEM a la vez. |

Se comparan con el **AIC** (menor = mejor, penaliza los parámetros de más) y con el **Moran de los residuos** (si sigue significativo, el modelo no capturó la estructura espacial).

El SAC de `spreg` solo existe por GMM y aquí no converge bien (ρ se pega al límite), así que se estima por **máxima verosimilitud** con una función corta, igual que `spreg` estima el SAR (se verifica que con λ = 0 da la misma verosimilitud).
""")

code(r"""
w = W["KNN (k = 6)"]
yk = yv[:, None]
fam = {}
fam["OLS"] = spreg.OLS(yk, Xv, w=w, name_y="log_tasa", name_x=nx)
fam["SLX"] = spreg.OLS(yk, Xv, w=w, slx_lags=1, name_y="log_tasa", name_x=nx)
fam["SAR"] = spreg.ML_Lag(yk, Xv, w=w, method="LU", name_y="log_tasa", name_x=nx)
fam["SEM"] = spreg.ML_Error(yk, Xv, w=w, method="LU", name_y="log_tasa", name_x=nx)
fam["SDM"] = spreg.ML_Lag(yk, Xv, w=w, slx_lags=1, method="LU", name_y="log_tasa", name_x=nx)
fam["SDEM"] = spreg.ML_Error(yk, Xv, w=w, slx_lags=1, method="LU", name_y="log_tasa", name_x=nx)

# --- SAC por máxima verosimilitud ------------------------------------------
from scipy.optimize import minimize
from scipy.stats import norm
Wd = w.full()[0]; N = len(yv)
autovalores = np.linalg.eigvals(Wd)                 # para log|I - aW| de forma rápida
Xc = np.column_stack([np.ones(N), Xv])

def logdet(a):
    return np.sum(np.log(1 - a * autovalores)).real

def verosimilitud_sac(par):
    rho, lam = par
    A = np.eye(N) - lam * Wd
    ys, Xs = A @ (yv - rho * (Wd @ yv)), A @ Xc       # se "filtran" los dos efectos espaciales
    b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
    e = ys - Xs @ b
    s2 = e @ e / N
    return -N / 2 * np.log(2 * np.pi * s2) - N / 2 + logdet(rho) + logdet(lam), b, s2, e, Xs

print(f"Control: log-verosimilitud del SAR en spreg = {fam['SAR'].logll:.2f}, con mi función (λ = 0) = {verosimilitud_sac([fam['SAR'].rho, 0])[0]:.2f}")
opt = minimize(lambda p: -verosimilitud_sac(p)[0], x0=[0.3, 0.3], bounds=[(-0.99, 0.99), (-0.99, 0.99)], method="L-BFGS-B")
rho_sac, lam_sac = opt.x
ll_sac, b_sac, s2_sac, e_sac, Xs_sac = verosimilitud_sac(opt.x)
ee_sac = np.sqrt(np.diag(s2_sac * np.linalg.inv(Xs_sac.T @ Xs_sac)))    # errores estándar dados ρ y λ
p_sac = 2 * (1 - norm.cdf(np.abs(b_sac / ee_sac)))
pred_sac = np.linalg.solve(np.eye(N) - rho_sac * Wd, Xc @ b_sac)          # forma reducida
print(f"SAC: ρ = {rho_sac:.3f}, λ = {lam_sac:.3f}, log-verosimilitud = {ll_sac:.2f}")
""")

code(r"""
def predicho(nombre, m):
    # Predicción "honesta": no usa la y observada de las vecinas (forma reducida en SAR/SDM)
    if nombre == "SAC":
        return pred_sac
    if nombre in ("SAR", "SDM"):
        return np.asarray(m.predy_e).ravel()
    return np.asarray(m.predy).ravel()

filas_fam, coefs_fam, pred_fam = [], {}, {}
for nombre, m in list(fam.items()) + [("SAC", None)]:
    if nombre == "SAC":
        aic, k, resid, par = -2 * ll_sac + 2 * (len(b_sac) + 2), len(b_sac) + 2, e_sac, f"ρ = {rho_sac:.3f}, λ = {lam_sac:.3f}"
        b, p = b_sac[1:len(nx) + 1], p_sac[1:len(nx) + 1]
    else:
        aic, k = m.aic, m.k
        resid = np.asarray(m.e_filtered if hasattr(m, "e_filtered") else m.u).ravel()
        par = (f"ρ = {m.rho:.3f}" if hasattr(m, "rho") else "") + (f"λ = {m.lam:.3f}" if hasattr(m, "lam") else "")
        est = m.z_stat if hasattr(m, "z_stat") else m.t_stat
        b = np.asarray(m.betas).ravel()[1:len(nx) + 1]
        p = np.array([t[1] for t in est[1:len(nx) + 1]])
    pred_fam[nombre] = predicho(nombre, m)
    mr = Moran(resid, w, permutations=999)
    filas_fam.append(dict(Modelo=nombre, Parametros=k, AIC=aic, R2_prediccion=np.corrcoef(yv, pred_fam[nombre])[0, 1] ** 2,
                          Parametro_espacial=par or "—", Moran_residuos=mr.I, p_Moran=mr.p_sim))
    coefs_fam[nombre] = [f"{bi:+.3f}{'*' if pi < 0.05 else ''}" for bi, pi in zip(b, p)]

familia = pd.DataFrame(filas_fam).sort_values("AIC").reset_index(drop=True)
familia.to_csv(SALIDAS / "familia_sar.csv", index=False)
mejor = familia.Modelo.iloc[0]
print(f"Mejor modelo por AIC: {mejor}")
print("R2_prediccion = correlación² entre y y la predicción que no usa la y de las vecinas (comparable entre modelos)")
familia.round(3)
""")

code(r"""
# Coeficientes β de cada modelo (* = p < 0.05). En SLX, SDM y SDEM además hay coeficientes θ de las vecinas (W_...)
pd.DataFrame(coefs_fam, index=nx)
""")

code(r"""
# Coeficientes de las vecinas (θ) e impactos del mejor modelo Durbin
print(fam["SDM"].summary.split("SPATIAL DURBIN MODEL IMPACTS")[1] if "SPATIAL DURBIN MODEL IMPACTS" in fam["SDM"].summary else "")
""")

md(r"""
**Mapas del mejor modelo.** Observado, predicho (sin usar la respuesta observada de las vecinas) y residuo. Si el residuo no muestra manchas grandes de un mismo color, el modelo capturó la estructura espacial.
""")

code(r"""
from matplotlib.colors import TwoSlopeNorm
datos["obs"] = yv
datos["mejor_pred"] = pred_fam[mejor]
datos["mejor_res"] = yv - pred_fam[mejor]
lim = np.nanpercentile(np.abs(datos.mejor_res), 98)
vmin, vmax = np.percentile(yv, [2, 98])
fig, ax = plt.subplots(1, 3, figsize=(22, 8))
for a, col, tit, kw, letra in [
        (ax[0], "obs", "Observado: log tasa de eventos", dict(cmap="YlOrRd", vmin=vmin, vmax=vmax), "A"),
        (ax[1], "mejor_pred", f"Predicho por el {mejor}", dict(cmap="YlOrRd", vmin=vmin, vmax=vmax), "B"),
        (ax[2], "mejor_res", f"Residuo del {mejor} (obs − pred)", dict(cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim)), "C")]:
    mapa_base(a, zona, alpha=0.5)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    datos.plot(ax=a, column=col, lw=0, legend=True, legend_kwds={"shrink": 0.6}, **kw)
    adornar(a, tit, letra)
mr = familia.set_index("Modelo").loc[mejor]
plt.suptitle(f"{mejor}: AIC = {mr.AIC:,.0f} | Moran de residuos = {mr.Moran_residuos:.3f} (p = {mr.p_Moran:.3f})", fontsize=14, fontweight="bold", y=1.03)
plt.tight_layout(); plt.savefig(FIG / "a08_mejor_modelo.png", dpi=200, bbox_inches="tight")
""")

code(r"""
# AIC y Moran de residuos de toda la familia, en una figura
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
f = familia.sort_values("AIC", ascending=False)
ax[0].barh(f.Modelo, f.AIC, color=["#A8442A" if m == mejor else "#9BB5B0" for m in f.Modelo])
ax[0].set_xlim(f.AIC.min() - 80, f.AIC.max() + 30); ax[0].set_xlabel("AIC (menor = mejor)")
ax[0].set_title("A. Ajuste penalizado", loc="left")
ax[1].barh(f.Modelo, f.Moran_residuos, color=["#A8442A" if p < 0.05 else "#9BB5B0" for p in f.p_Moran])
ax[1].axvline(0, c="k", lw=0.8); ax[1].set_xlabel("I de Moran de los residuos (oscuro = p < 0.05)")
ax[1].set_title("B. ¿Queda estructura espacial?", loc="left")
for a in ax: a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "a09_familia_sar.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué modelo gana? ¿Qué significa que las variables de las vecinas (θ) sean significativas? ¿Dónde quedan los residuos más grandes y qué podría faltar ahí?_")

md("## 7. Comparación de modelos")

code(r"""
resumen = pd.concat([
    pd.DataFrame([dict(Matriz="—", Modelo="Binomial negativa (conteos)", R2=np.corrcoef(y, datos.pred_nb)[0, 1] ** 2,
                       AIC=binneg.aic, Parametro_espacial=f"α = {binneg.params['alpha']:.2f}",
                       Moran_residuos=Moran(datos.res_nb.values, W['KNN (k = 6)'], permutations=999).I, p_Moran=np.nan)]),
    tabla_modelos], ignore_index=True)
resumen.to_csv(SALIDAS / "comparacion_modelos.csv", index=False)
datos.drop(columns=[c for c in datos.columns if c.startswith("pred_")]).to_file(SALIDAS / "cuencas_modelos.gpkg", driver="GPKG")
print("Guardado: comparacion_modelos.csv y cuencas_modelos.gpkg (con residuos y LISA para mapear en ArcGIS)")
resumen.round(3)
""")

md(r"""
**Notas para la interpretación**
- El AIC de la binomial negativa (conteos) no se compara con el de OLS/SAR/SEM (log tasa): son respuestas distintas. Dentro de cada familia, sí.
- El R² de SAR y SEM es un pseudo-R²: sirve para comparar, no es exactamente el R² de OLS.
- Los modelos CAR y la GWR (Parte III del libro, después de SAR) quedan como siguiente paso.

**Mi interpretación final:** _en tres o cuatro líneas, ¿qué controla la densidad de movimientos en masa en tus cuencas, y qué agrega considerar el espacio?_
""")

guardar(nb, C, sys.argv[1])
