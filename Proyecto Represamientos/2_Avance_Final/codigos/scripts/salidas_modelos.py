# Output completo (β, error estándar, z, p, IC 95 %) de cada modelo depurado de la secuencia, y desviación estándar de
# cada covariable en sus unidades para poder interpretar los coeficientes.
#   python salidas_modelos.py  ->  salidas/final/output_*.csv
import pathlib, warnings
import numpy as np, pandas as pd, geopandas as gpd, statsmodels.api as sm, spreg
from libpysal import weights
warnings.filterwarnings("ignore")
S = pathlib.Path(r"D:\Maestria\Avance2\salidas"); O = S / "final"
d = pd.read_csv(S / "car" / "car_datos.csv"); g = gpd.read_file(S / "cuencas_modelos.gpkg"); assert np.allclose(g.n_mm, d.n_mm)
c = g.copy(); c["geometry"] = g.representative_point(); w = weights.KNN.from_dataframe(c, k=6); w.transform = "r"
n, la = d.n_mm.values, np.log(d.Area_km2.values); y = (np.log(n + 1) - la)[:, None]
todas = (S / "car" / "car_vars.txt").read_text().split()
V2 = [v for v in todas if v not in ("Integral_Hipsometrica", "Curv_Plano_media")]
V3 = ["Pct_conect", "log_Vf", "Z_media_m", "Lluvia_media_anual_mm", "Geo_Ignea", "Geo_Metamorfica"]; V4 = ["Pct_conect", "Z_media_m", "Lluvia_media_anual_mm", "Geo_Ignea"]
pd.options.display.width = 160; pd.options.display.float_format = "{:.4g}".format
def tab(nom, idx, b, se, z, p, exp=False):
    t = pd.DataFrame({"beta": b, "ee": se, "z": z, "p": p, "inf": b - 1.96 * se, "sup": b + 1.96 * se}, index=idx)
    if exp: t["exp_b"] = np.exp(t.beta); t["exp_inf"] = np.exp(t.inf); t["exp_sup"] = np.exp(t["sup"])
    t.to_csv(O / f"output_{nom}.csv"); print("\n==", nom); print(t)
m = sm.GLM(n, sm.add_constant(d[V2]), family=sm.families.NegativeBinomial(alpha=1.55), offset=la).fit()
tab("bn", m.params.index, m.params.values, m.bse.values, m.tvalues.values, m.pvalues.values, True); print("ll", m.llf, "AIC", m.aic, "dev", m.deviance, "pseudoR2", 1 - m.deviance / m.null_deviance)
def esp(nom, X, names, **k):
    r = spreg.ML_Lag(y, X, w=w, method="LU", **k); b = r.betas.ravel(); z = np.array(r.z_stat)
    tab(nom, ["const"] + names + ["rho"], b, r.std_err, z[:, 0], z[:, 1]); print("ll", r.logll, "AIC", r.aic, "pr2", r.pr2, "R2 esp", r.pr2_e); return b
Xs = d[V3].values.astype(float); b = esp("sar", Xs, V3); print("efecto total SAR:", dict(zip(V3, (b[1:-1] / (1 - b[-1])).round(3))))
X4 = d[V4].values.astype(float); b = esp("sdm", np.hstack([X4, w.sparse @ X4]), V4 + ["W_" + v for v in V4])
k = len(V4); rho = b[-1]; W = w.sparse.toarray(); A = np.linalg.inv(np.eye(len(d)) - rho * W)
for j, v in enumerate(V4):
    M = A @ (np.eye(len(d)) * b[1 + j] + W * b[1 + k + j]); di = np.trace(M) / len(d); to = M.sum() / len(d); print(f"SDM {v}: directo {di:.3f} indirecto {to - di:.3f} total {to:.3f}")
t = pd.read_csv(S / "cuencas_tabla.csv"); 
print(t[[v for v in todas if v in t.columns]].agg(["mean", "std", "median"]).T)
print("std Vf", t.filter(like="Vf").agg(["mean", "std", "median"]).T, "std logVf", np.log(t.Vf_mediana).std())
