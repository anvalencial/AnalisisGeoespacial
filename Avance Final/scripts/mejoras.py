# Análisis complementarios según el libro del curso (caps. 4, 7, 8 y 12):
#   1. LISA con corrección por pruebas múltiples (FDR, Benjamini–Hochberg)
#   2. Binomial negativa con ceros inflados (ZINB) frente a la NB, con prueba de Vuong
#   3. Regionalización como en el libro (Ward con restricción de vecindad KNN) y regímenes con esas regiones
#   python mejoras.py  ->  salidas/mejoras/*.csv y figuras/m01_lisa_fdr.png, m02_regionalizacion.png
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)
import warnings; warnings.filterwarnings("ignore")
from matplotlib.patches import Patch
import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedNegativeBinomialP
from scipy import stats
from libpysal import weights
from esda.moran import Moran_Local
from esda import fdr
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import spreg

OUT = SALIDAS / "mejoras"; OUT.mkdir(parents=True, exist_ok=True)
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]
zona = gpd.read_file(GDB, layer="zona_estudio"); CRS = zona.crs
cu = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg").to_crs(CRS)
cu["log_Vf"] = np.log(cu["Vf_mediana"])
datos = cu.dropna(subset=VARS).reset_index(drop=True)          # mismo orden que car_datos.csv
car = pd.read_csv(SALIDAS / "car" / "car_datos.csv")
assert np.allclose(car["n_mm"].values, datos["n_mm"].values)
Z = car[VARS]                                                   # ya estandarizadas
y = datos["n_mm"].values; area = datos["Area_km2"].values; offset = np.log(area)
log_tasa = np.log((y + 1) / area)
cent = datos.copy(); cent["geometry"] = datos.geometry.representative_point()
w = weights.KNN.from_dataframe(cent, k=6); w.transform = "R"
res = {}

def lienzo(n=2):
    fig, axs = plt.subplots(1, n, figsize=(6.4 * n, 7.6))
    for ax in axs: mapa_base(ax, zona); zona.boundary.plot(ax=ax, color="0.15", lw=0.7, zorder=6)
    return fig, axs

# ---------------- 1. LISA con FDR ----------------
lisa = Moran_Local(log_tasa, w, permutations=999, seed=42)
cuad = pd.Series(lisa.q).map({1: "Alto-Alto", 2: "Bajo-Alto", 3: "Bajo-Bajo", 4: "Alto-Bajo"}).values
umbral = fdr(lisa.p_sim, 0.05)
datos["LISA_005"] = np.where(lisa.p_sim < 0.05, cuad, "No significativa")
datos["LISA_FDR"] = np.where(lisa.p_sim <= umbral, cuad, "No significativa")
tab = pd.DataFrame({"p < 0.05": datos.LISA_005.value_counts(), f"FDR (p ≤ {umbral:.4f})": datos.LISA_FDR.value_counts()}).fillna(0).astype(int)
tab.to_csv(OUT / "lisa_fdr.csv"); print("\n1. LISA (log tasa, KNN 6)\n", tab)
res["umbral_fdr"] = umbral
COL = {"Alto-Alto": "#c0392b", "Bajo-Bajo": "#2e6da4", "Alto-Bajo": "#f0a07a", "Bajo-Alto": "#9cc3e6", "No significativa": "#e9e6df"}
fig, axs = lienzo()
for ax, campo, tit, letra in [(axs[0], "LISA_005", "LISA sin corrección (p < 0.05)", "A"),
                              (axs[1], "LISA_FDR", f"LISA con FDR (p ≤ {umbral:.3f})", "B")]:
    for c, col in COL.items():
        sub = datos[datos[campo] == c]
        if len(sub): sub.plot(ax=ax, color=col, edgecolor="none", zorder=4 if c != "No significativa" else 3)
    n = datos[campo].value_counts()
    ax.legend(handles=[Patch(color=COL[c], label=f"{c} ({n.get(c, 0)})") for c in COL], loc="lower left", fontsize=7.5, framealpha=0.92)
    adornar(ax, tit, letra=letra, crs=CRS)
fig.tight_layout(); fig.savefig(FIG / "m01_lisa_fdr.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------- 2. ZINB frente a NB ----------------
X = sm.add_constant(Z)
po = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
nb = sm.NegativeBinomial(y, X, offset=offset).fit(start_params=np.append(po.params.values, 1.0), maxiter=2000, disp=0)
Xi = sm.add_constant(car[["Pct_conect", "log_Vf", "Z_media_m", "Lluvia_media_anual_mm"]])     # parte de "ceros estructurales"
Xi["log_area"] = (offset - offset.mean()) / offset.std()
zi = ZeroInflatedNegativeBinomialP(y, X, exog_infl=Xi, offset=offset, inflation="logit")
ini = np.concatenate([np.zeros(Xi.shape[1]), nb.params.values])
zinb = zi.fit(start_params=ini, method="bfgs", maxiter=3000, disp=0)
ll_nb = nb.model.loglikeobs(nb.params.values); ll_zi = zi.loglikeobs(zinb.params.values)
m = ll_zi - ll_nb
k_dif = len(zinb.params) - len(nb.params)
v = (m.sum() - k_dif / 2 * np.log(len(m))) / (np.sqrt(len(m)) * m.std(ddof=1))   # Vuong con corrección BIC
p_v = 1 - stats.norm.cdf(v)
ceros_obs = (y == 0).mean()
ceros_nb = np.mean(stats.nbinom.pmf(0, 1 / nb.params["alpha"], 1 / (1 + nb.params["alpha"] * nb.predict(X, offset=offset))))
ceros_zi = zinb.predict(X, exog_infl=Xi, offset=offset, which="prob-zero").mean() if hasattr(zinb, "predict") else np.nan
comp = pd.DataFrame({"Modelo": ["Poisson", "Binomial negativa", "ZINB"],
                     "AIC": [po.aic, nb.aic, zinb.aic], "BIC": [po.bic_llf if hasattr(po, "bic_llf") else np.nan, nb.bic, zinb.bic],
                     "logL": [po.llf, nb.llf, zinb.llf], "Ceros_predichos_%": [np.mean(np.exp(-po.mu)) * 100, ceros_nb * 100, ceros_zi * 100]})
comp.to_csv(OUT / "zinb_vs_nb.csv", index=False)
infl = pd.DataFrame({"coef": zinb.params[[c for c in zinb.params.index if c.startswith("inflate_")]],
                     "p": zinb.pvalues[[c for c in zinb.params.index if c.startswith("inflate_")]]})
infl.to_csv(OUT / "zinb_inflacion.csv")
cnt = pd.DataFrame({"IRR_NB": np.exp(nb.params[VARS]), "IRR_ZINB": np.exp(zinb.params[VARS]), "p_ZINB": zinb.pvalues[VARS]})
cnt.to_csv(OUT / "zinb_irr.csv")
print(f"\n2. Ceros observados {ceros_obs:.1%}\n", comp.round(1), f"\nVuong (ZINB vs NB, corr. BIC) z = {v:.2f}, p = {p_v:.4f}")
print("Parte de inflación (logit de ser cero estructural):\n", infl.round(3)); print(cnt.round(3))
res.update(vuong_z=v, vuong_p=p_v, ceros_obs=ceros_obs)

# ---------------- 3. Regionalización con restricción de vecindad ----------------
cont = [c for c in VARS if not c.startswith("Geo_") and c != "Dens_vias"]
wb = weights.KNN.from_dataframe(cent, k=6)
sil = {}
for k in range(2, 9):
    lab = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=wb.sparse).fit_predict(Z[cont])
    sil[k] = silhouette_score(Z[cont], lab)
print("\n3. Silueta Ward + KNN:", {k: round(s, 3) for k, s in sil.items()})
reg = AgglomerativeClustering(n_clusters=4, linkage="ward", connectivity=wb.sparse).fit_predict(Z[cont])
datos["Region_kmeans"] = "R" + car["region"].astype(int).astype(str)
datos["Region_ward"] = "W" + (reg + 1).astype(str)
perfil = Z[cont].groupby(datos["Region_ward"]).mean().round(2)
perfil["n_cuencas"] = datos.Region_ward.value_counts(); perfil["tasa_media"] = pd.Series(y / area).groupby(datos["Region_ward"].values).mean().round(3)
perfil.to_csv(OUT / "regiones_ward_perfil.csv"); print(perfil)
yv = log_tasa[:, None]; Xc = Z[VARS].values
filas = []
for nombre, r in [("K-means de eventos (actual)", datos.Region_kmeans.values), ("Ward + vecindad (libro)", datos.Region_ward.values)]:
    mr = spreg.OLS_Regimes(yv, Xc, list(map(str, r)), name_x=VARS, name_y="log_tasa", regime_err_sep=False)
    filas.append(dict(Regiones=nombre, R2=mr.r2, AIC=mr.aic, Chow=mr.chow.joint[0], p_Chow=mr.chow.joint[1]))
ols = spreg.OLS(yv, Xc, name_x=VARS)
filas.append(dict(Regiones="Sin regímenes (OLS)", R2=ols.r2, AIC=ols.aic, Chow=np.nan, p_Chow=np.nan))
reg_t = pd.DataFrame(filas); reg_t.to_csv(OUT / "regimenes_comparacion.csv", index=False); print(reg_t.round(3))
datos[["ID_Salida", "LISA_005", "LISA_FDR", "Region_kmeans", "Region_ward"]].to_csv(OUT / "cuencas_mejoras.csv", index=False)

PAL = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
fig, axs = lienzo()
for ax, campo, tit, letra in [(axs[0], "Region_kmeans", "Regiones actuales: K-means de los eventos", "A"),
                              (axs[1], "Region_ward", "Regionalización: Ward con vecindad KNN", "B")]:
    cats = sorted(datos[campo].unique())
    for c, col in zip(cats, PAL): datos[datos[campo] == c].plot(ax=ax, color=col, edgecolor="none", zorder=4)
    ax.legend(handles=[Patch(color=col, label=f"{c} ({(datos[campo] == c).sum()})") for c, col in zip(cats, PAL)], loc="lower left", fontsize=8, framealpha=0.92)
    adornar(ax, tit, letra=letra, crs=CRS)
fig.tight_layout(); fig.savefig(FIG / "m02_regionalizacion.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)
pd.Series(res).to_csv(OUT / "resumen.csv"); print("\nlisto")
