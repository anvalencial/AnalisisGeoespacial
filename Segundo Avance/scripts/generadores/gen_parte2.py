import sys
from comun_nb import SETUP, CARGA, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Patrón de puntos (parte 2): ¿aleatorio o agrupado?
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

Hipótesis nula de todo el notebook: **aleatoriedad espacial completa (CSR)**, es decir, los eventos caen con igual probabilidad en cualquier parte de la ventana.

1. Cuadrantes: ¿los conteos son parejos?
2. Densidad de kernel: ¿dónde está la intensidad?
3. Vecino más cercano: ¿los eventos están más cerca entre sí de lo esperado?
4. Funciones G, F, K y L con envolventes: ¿a qué escala hay agrupamiento?

Corresponde a las secciones *Kernel Density Estimation* y *Randomness & clustering* del notebook del curso `10_PointPatternAnalysis`.
""")

code(SETUP)
code(CARGA)

md(r"""
## 1. Análisis de cuadrantes
Se divide el área en celdas iguales y se cuentan los eventos en cada una. Bajo CSR los conteos siguen una distribución de Poisson, cuya media es igual a la varianza.

- **Razón varianza/media (VMR):** 1 = aleatorio; > 1 = agrupado (muchas celdas vacías y pocas muy llenas); < 1 = regular.
- **Prueba:** χ² = (m − 1)·VMR con m − 1 grados de libertad.

**Dos formas de hacerlo:**
1. `QStatistic` de `pointpats`, como en el curso. Usa el **rectángulo** que envuelve los puntos, así que incluye áreas fuera de tu ventana.
2. Una versión propia con la **ventana real**: solo se usan las celdas con al menos 50 % de su área dentro de la zona de estudio.

Compararlas muestra por qué la ventana importa.
""")

code(r"""
from pointpats import QStatistic

q = QStatistic(xy, shape="rectangle", nx=20, ny=20)
print(f"QStatistic (rectángulo envolvente, 20 × 20 celdas): χ² = {q.chi2:,.0f}, gl = {q.df}, p = {q.chi2_pvalue:.3g}")
q.plot()
""")

code(r"""
from shapely.geometry import box
from shapely import contains_xy
from scipy import stats

def cuadrantes(lado_m):
    x0 = np.arange(xmin, xmax, lado_m); y0 = np.arange(ymin, ymax, lado_m)
    X0, Y0 = [a.ravel() for a in np.meshgrid(x0, y0)]
    # Fracción de cada celda dentro de la ventana: se prueba una grilla de 10 × 10 puntos por celda.
    # Es mucho más rápido que intersecar cada celda con el borde detallado de la zona.
    u = (np.arange(10) + 0.5) / 10 * lado_m
    UX, UY = [a.ravel() for a in np.meshgrid(u, u)]
    frac = contains_xy(ventana, X0[:, None] + UX, Y0[:, None] + UY).mean(axis=1)
    malla = gpd.GeoDataFrame({"frac": frac},
                             geometry=[box(x, y, x + lado_m, y + lado_m) for x, y in zip(X0, Y0)], crs=mm.crs)
    malla = malla[malla.frac >= 0.5].reset_index(drop=True)
    malla["conteo"] = gpd.sjoin(mm[["geometry"]], malla, predicate="within").groupby("index_right").size()
    malla["conteo"] = malla["conteo"].fillna(0).astype(int)
    c = malla["conteo"]
    vmr = c.var() / c.mean()
    chi2 = (len(c) - 1) * vmr
    return malla, dict(lado_km=lado_m / 1e3, celdas=len(c), media=c.mean(), varianza=c.var(),
                       vacias_pct=(c == 0).mean() * 100, VMR=vmr, chi2=chi2,
                       p=stats.chi2.sf(chi2, len(c) - 1))

# El resultado depende del tamaño del cuadrante: se prueban tres
resultados, mallas = [], {}
for lado in [2_000, 5_000, 10_000]:
    malla, r = cuadrantes(lado)
    mallas[lado] = malla; resultados.append(r)
pd.DataFrame(resultados).round(3)
""")

code(r"""
malla = mallas[5_000]
r5 = pd.DataFrame(resultados).set_index("lado_km").loc[5.0]
fig, ax = plt.subplots(1, 2, figsize=(15, 7.5), gridspec_kw={"width_ratios": [1, 1]})
mapa_base(ax[0], zona)
# Cortes enteros: los conteos son números enteros
maximo = int(malla.conteo.max())
cortes = [2, 5, 10, 25, 50, maximo]
etiquetas = ["1–2", "3–5", "6–10", "11–25", "26–50", f"51–{maximo}"]
malla[malla.conteo > 0].plot(column="conteo", cmap="YlOrRd", scheme="UserDefined", classification_kwds={"bins": cortes},
                             legend=True, ax=ax[0], lw=0.1, edgecolor="0.6", alpha=0.85,
                             legend_kwds={"loc": "lower left", "title": "Eventos por celda", "labels": etiquetas})
zona.boundary.plot(ax=ax[0], color="k", lw=0.8)
adornar(ax[0], "Conteo en cuadrantes de 5 km (celdas vacías sin color)", "A")

c = malla["conteo"]; k = np.arange(0, int(np.percentile(c, 99)) + 2)
ax[1].bar(k[:-1], np.histogram(c, bins=k, density=True)[0], width=0.9, color="0.65", label="Observado")
ax[1].plot(k[:-1], stats.poisson.pmf(k[:-1], c.mean()), "o-", color="#A32D2D", ms=4, label=f"Poisson con la misma media ({c.mean():.1f})")
ax[1].set_xlabel("Eventos por celda"); ax[1].set_ylabel("Proporción de celdas")
ax[1].set_title("B. Distribución de los conteos frente a CSR", loc="left")
ax[1].text(0.97, 0.75, f"VMR = {r5.VMR:.1f}\nχ² = {r5.chi2:,.0f}\np < 0.001\nCeldas vacías: {r5.vacias_pct:.0f} %",
           transform=ax[1].transAxes, ha="right", va="top", fontsize=10,
           bbox=dict(boxstyle="round", facecolor="white", edgecolor="0.7"))
ax[1].legend(loc="upper right"); ax[1].spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "p07_cuadrantes.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿el VMR cambia con el tamaño de la celda? ¿Qué te dice eso de la escala del agrupamiento? ¿Por qué el χ² del rectángulo es distinto al de la ventana?_")

md(r"""
## 2. Densidad de kernel (KDE)
Sobre cada evento se pone una "campana" gaussiana y se suman todas: el resultado es una superficie de intensidad (eventos/km²).

**El ancho de banda h** es el radio de influencia de cada campana y es la decisión más importante:
- **Silverman** para dos dimensiones: h = σ · n^(−1/6), donde σ es el promedio de las desviaciones estándar en x y y. Da una visión regional.
- **h = 5 km**: muestra focos más locales.

Se evalúa en una malla de 1 km recortada a la ventana, y se guarda como GeoTIFF para usarlo después (por ejemplo, en la K no homogénea).
""")

code(r"""
import rasterio
from rasterio.transform import from_origin
from shapely import contains_xy
from sklearn.neighbors import KernelDensity

RES = 1000
gx = np.arange(xmin + RES / 2, xmax, RES)
gy = np.arange(ymax - RES / 2, ymin, -RES)
GX, GY = np.meshgrid(gx, gy)
dentro = contains_xy(ventana, GX, GY)

def kde(p, h):
    est = KernelDensity(bandwidth=h, kernel="gaussian", rtol=1e-3).fit(p)
    z = np.full(GX.shape, np.nan)
    z[dentro] = np.exp(est.score_samples(np.column_stack([GX[dentro], GY[dentro]])))
    return z * len(p) * 1e6          # densidad de probabilidad -> eventos/km²

h_silverman = xy.std(axis=0, ddof=1).mean() * n ** (-1 / 6)
print(f"Ancho de banda de Silverman: {h_silverman / 1e3:.1f} km")
dens = {"Silverman": kde(xy, h_silverman), "5 km": kde(xy, 5_000)}

perfil = dict(driver="GTiff", height=GX.shape[0], width=GX.shape[1], count=1, dtype="float32",
              crs=mm.crs, transform=from_origin(xmin, ymax, RES, RES), nodata=np.nan, compress="deflate")
for nombre, z in dens.items():
    with rasterio.open(SALIDAS / f"kde_{nombre.replace(' ', '')}.tif", "w", **perfil) as dst:
        dst.write(z.astype("float32"), 1)
""")

code(r"""
fig, ax = plt.subplots(1, 2, figsize=(15, 8))
for a, (nombre, z), letra in zip(ax, dens.items(), ["A", "B"]):
    mapa_base(a, zona)
    zz = np.ma.masked_invalid(z)
    niveles = np.linspace(np.nanpercentile(z, 30), np.nanmax(z), 12)    # el 30 % más bajo queda transparente
    cf = a.contourf(GX, GY, zz, levels=niveles, cmap="YlOrRd", alpha=0.75, extend="neither")
    a.contour(GX, GY, zz, levels=niveles[::2], colors="#712B13", linewidths=0.4, alpha=0.6)
    a.scatter(xy[:, 0], xy[:, 1], s=0.15, c="k", alpha=0.25)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    plt.colorbar(cf, ax=a, shrink=0.55, label="Intensidad (eventos/km²)", format="%.2f")
    h = h_silverman if nombre == "Silverman" else 5000
    adornar(a, f"Densidad de kernel, h = {h / 1e3:.1f} km" + (" (Silverman)" if nombre == "Silverman" else ""), letra)
plt.tight_layout(); plt.savefig(FIG / "p08_kde.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿dónde están los focos con cada ancho de banda? ¿Coinciden con tus cuencas seleccionadas (compáralo con el mapa de la parte 1)? ¿Cuál ancho de banda usarías en la presentación y por qué?_")

md(r"""
## 3. Vecino más cercano
Para cada evento se mide la distancia a su vecino más cercano (d₁), y luego al 2.º, 3.º… hasta el 20.º.

**Índice de Clark–Evans:** R = d̄₁ observada / d̄₁ esperada bajo CSR, con d̄₁ esperada = 0.5·√(A/n).
R < 1 = agrupado, R = 1 = aleatorio, R > 1 = regular. Se acompaña de una prueba z.

La curva por orden muestra hasta qué vecino el patrón sigue siendo más cercano de lo esperado.
""")

code(r"""
from scipy.spatial import cKDTree
from scipy.special import gamma

K = 20
d, _ = cKDTree(xy).query(xy, k=K + 1)
d = d[:, 1:]                                     # se descarta la distancia de cada punto a sí mismo
esperada_1 = 0.5 * np.sqrt(A / n)
R = d[:, 0].mean() / esperada_1
z = (d[:, 0].mean() - esperada_1) / (0.26136 * np.sqrt(A) / n)
print(f"d₁ media = {d[:, 0].mean():.0f} m | mediana = {np.median(d[:, 0]):.0f} m | esperada CSR = {esperada_1:.0f} m")
print(f"Clark–Evans R = {R:.3f}, z = {z:.1f}, p = {2 * stats.norm.sf(abs(z)):.2g}")

orden = np.arange(1, K + 1)
lam_m2 = n / A
esperada_k = gamma(orden + 0.5) / (gamma(orden) * np.sqrt(np.pi * lam_m2))   # media del k-ésimo vecino bajo CSR
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(orden, d.mean(axis=0), "o-", label="Media observada")
ax.plot(orden, np.median(d, axis=0), "s-", label="Mediana observada")
ax.plot(orden, esperada_k, "k--", label="Esperada CSR")
ax.set_xlabel("Orden del vecino"); ax.set_ylabel("Distancia (m)"); ax.set_xticks(orden); ax.legend()
plt.tight_layout(); plt.savefig(FIG / "p09_vecino_mas_cercano.png", dpi=200, bbox_inches="tight")
""")

md("**Mi interpretación:** _¿qué significa el valor de R? ¿A partir de qué orden las curvas observada y esperada se acercan?_")

md(r"""
## 4. Funciones G, F, K y L
Cada función se calcula para muchas distancias d y se compara con una **envolvente**: el rango de valores en 39 patrones simulados bajo CSR **dentro de la ventana real**, con el mismo número de puntos. Si la curva observada sale de la envolvente, el patrón no es compatible con el azar a esa distancia (con 39 simulaciones, nivel aproximado de 5 %).

| Función | Qué mide | Si hay agrupamiento… |
|---|---|---|
| G(d) | Proporción de eventos con su vecino más cercano a menos de d | queda **por encima** |
| F(d) | Proporción de puntos al azar con un evento a menos de d (espacio vacío) | queda **por debajo** |
| L(d) − d | Transformación de la K de Ripley (todos los vecinos a menos de d) | queda **por encima de 0** |

En el curso se usan `g_test` y `f_test` de `pointpats`, que simulan dentro de la envolvente convexa. Aquí se programan para simular dentro de la ventana real. K y L no tienen corrección de borde, así que conviene mirar distancias pequeñas frente al tamaño de la zona.
""")

code(r"""
rng = np.random.default_rng(42)

def csr(n_pts):
    # puntos uniformes dentro de la ventana, por rechazo
    out = np.empty((0, 2))
    while len(out) < n_pts:
        q_ = rng.uniform([xmin, ymin], [xmax, ymax], size=(int(n_pts * 1.6), 2))
        out = np.vstack([out, q_[contains_xy(ventana, q_[:, 0], q_[:, 1])]])
    return out[:n_pts]

def G(p, dist):
    d1 = cKDTree(p).query(p, k=2)[0][:, 1]
    return np.searchsorted(np.sort(d1), dist, side="right") / len(p)

def F(p, dist, ref):
    d1 = cKDTree(p).query(ref, k=1)[0]
    return np.searchsorted(np.sort(d1), dist, side="right") / len(ref)

def L(p, dist):
    t = cKDTree(p)
    pares = t.count_neighbors(t, dist) - len(p)          # pares ordenados, sin contar el propio punto
    k = A * pares / (len(p) * (len(p) - 1))
    return np.sqrt(k / np.pi) - dist

NSIM = 39
dist_gf = np.linspace(0, 3000, 121)
dist_l = np.linspace(250, 20000, 80)
ref = csr(5000)                                          # puntos de referencia para F
obs = dict(G=G(xy, dist_gf), F=F(xy, dist_gf, ref), L=L(xy, dist_l))
sims = {k: [] for k in obs}
for _ in range(NSIM):
    s = csr(n)
    sims["G"].append(G(s, dist_gf)); sims["F"].append(F(s, dist_gf, ref)); sims["L"].append(L(s, dist_l))
sims = {k: np.array(v) for k, v in sims.items()}
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
titulos = {"G": "A. G(d): vecino más cercano", "F": "B. F(d): espacio vacío", "L": "C. L(d) − d: todos los vecinos"}
for a, k, dd in zip(ax, ["G", "F"], [dist_gf, dist_gf]):
    a.fill_between(dd / 1e3, sims[k].min(0), sims[k].max(0), color="#B4B2A9", alpha=0.8, label="Envolvente CSR (39 sim.)")
    a.plot(dd / 1e3, sims[k].mean(0), "k--", lw=0.8, label="Media CSR")
    a.plot(dd / 1e3, obs[k], color="#A32D2D", lw=2, label="Observado")
    a.set_xlabel("d (km)"); a.set_ylabel(k + "(d)"); a.legend(loc="lower right"); a.set_title(titulos[k], loc="left")

# En L la curva observada es tan grande que la envolvente queda "aplastada" contra cero.
# Se usa escala symlog: lineal cerca de 0 (donde está la envolvente) y logarítmica para valores grandes.
a = ax[2]
a.fill_between(dist_l / 1e3, sims["L"].min(0), sims["L"].max(0), color="#B4B2A9", alpha=0.9, label="Envolvente CSR (39 sim.)")
a.plot(dist_l / 1e3, sims["L"].mean(0), "k--", lw=0.8, label="Media CSR")
a.plot(dist_l / 1e3, obs["L"], color="#A32D2D", lw=2, label="Observado")
a.axhline(0, color="k", lw=0.5)
a.set_yscale("symlog", linthresh=200)
a.set_xlabel("d (km)"); a.set_ylabel("L(d) − d (m), escala symlog"); a.legend(loc="center right"); a.set_title(titulos["L"], loc="left")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "p10_ripley.png", dpi=200, bbox_inches="tight")

fuera = obs["L"] > sims["L"].max(0)
print(f"L(d) − d por encima de la envolvente en {fuera.sum()} de {len(dist_l)} distancias "
      f"(de {dist_l[fuera].min() / 1e3:.2f} a {dist_l[fuera].max() / 1e3:.1f} km)" if fuera.any() else "L dentro de la envolvente")
print(f"Máximo de L(d) − d: {obs['L'].max():,.0f} m a d = {dist_l[obs['L'].argmax()] / 1e3:.1f} km")
""")

md("""
**Mi interpretación:**
- _¿A qué distancias sale cada curva de la envolvente?_
- _¿Por qué G queda arriba y F abajo si ambas indican agrupamiento?_
- _Ojo: ¿este agrupamiento prueba que los deslizamientos se influyen entre sí, o podría ser solo que hay más donde el terreno es más propenso? (Esto se responde con la K no homogénea, en la parte 3.)_
""")

guardar(nb, C, sys.argv[1])
