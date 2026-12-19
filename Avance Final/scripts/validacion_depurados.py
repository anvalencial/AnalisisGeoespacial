# Validación cruzada espacial de los modelos depurados (mismas 10 particiones de bloques de 20 km que validacion_areas.py)
# Cada modelo se ajusta con las variables que entraron a su paso de la secuencia y se compara con el completo.
#   python validacion_depurados.py   ->  salidas/validacion/comparacion_depurados.csv
# El BYM depurado se valida con validacion_bym_depurado.R; si ya corrió, se incluye en la tabla.
import pathlib, warnings
import numpy as np, pandas as pd, geopandas as gpd, statsmodels.api as sm, spreg
from libpysal import weights
warnings.filterwarnings("ignore")
S = pathlib.Path(r"D:\Maestria\Avance2\salidas"); V = S / "validacion"
d = pd.read_csv(S / "car" / "car_datos.csv"); fold = pd.read_csv(V / "particiones.csv").fold.values
todas = (S / "car" / "car_vars.txt").read_text().split()
g = gpd.read_file(S / "cuencas_modelos.gpkg"); assert np.allclose(g.n_mm, d.n_mm)
pts = g.geometry.representative_point(); xy = np.column_stack([pts.x, pts.y])
n, area = d.n_mm.values, d.Area_km2.values; y = np.log((n + 1) / area); N = len(d)
paso = {"BN": [v for v in todas if v not in ("Integral_Hipsometrica", "Curv_Plano_media")],
        "SAR": ["Pct_conect", "log_Vf", "Z_media_m", "Lluvia_media_anual_mm", "Geo_Ignea", "Geo_Metamorfica"],
        "SDM": ["Pct_conect", "Z_media_m", "Lluvia_media_anual_mm", "Geo_Ignea"]}
W = weights.KNN.from_array(xy, k=6); W.transform = "r"; Wd = W.sparse.toarray()

def cv(tipo, vs):
    X = d[vs].values.astype(float); WX = Wd @ X; p = X.shape[1]; pr = np.full(N, np.nan); mu = np.full(N, np.nan)
    for k in range(1, 11):
        te = fold == k; tr = ~te; Xc = np.column_stack([np.ones(te.sum()), X[te]])
        if tipo == "BN":
            m = sm.GLM(n[tr], sm.add_constant(X[tr]), family=sm.families.NegativeBinomial(alpha=1.55), offset=np.log(area[tr])).fit()
            mu[te] = m.predict(Xc, offset=np.log(area[te])); pr[te] = np.log((mu[te] + 1) / area[te]); continue
        w = weights.KNN.from_array(xy[tr], k=6); w.transform = "r"; slx = int(tipo == "SDM")
        b = spreg.ML_Lag(y[tr][:, None], X[tr], w=w, slx_lags=slx, method="LU").betas.ravel(); rho = b[-1]
        t = Xc @ b[:p + 1] + (WX[te] @ b[p + 1:2 * p + 1] if slx else 0)
        pr[te] = np.linalg.solve(np.eye(te.sum()) - rho * Wd[np.ix_(te, te)], rho * (Wd[np.ix_(te, tr)] @ y[tr]) + t)
    if tipo != "BN": mu = np.clip(np.exp(pr) * area - 1, 0, None)
    return pr, mu

def medidas(pr, mu):
    r2 = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    top = pd.Series(mu / area).rank(ascending=False, method="first").values <= 0.2 * N
    r2f = [1 - ((y[fold == k] - pr[fold == k]) ** 2).sum() / ((y[fold == k] - y.mean()) ** 2).sum() for k in range(1, 11)]
    return dict(R2=r2, RMSE=np.sqrt(((y - pr) ** 2).mean()), captura=100 * n[top].sum() / n.sum(), ecm_fold=[((y[fold == k] - pr[fold == k]) ** 2).mean() for k in range(1, 11)])

filas = []
for t, vs in paso.items():
    for nombre, v in (("completo", todas), ("depurado", vs)):
        filas.append(dict(modelo=t, version=nombre, n_vars=len(v), **medidas(*cv(t, v)))); print(filas[-1], flush=True)
for nombre, arch, nv in (("completo", "pred_bym.csv.acum", 12), ("depurado", "pred_bym_dep1.csv", 4), ("depurado + log Vf", "pred_bym_dep2.csv", 5)):
    if (V / arch).exists():
        b = pd.read_csv(V / arch)
        if len(b) == N:
            b = b.sort_values("id"); mu = b.iloc[:, 2].values
            filas.append(dict(modelo="BYM", version=nombre, n_vars=nv, **medidas(np.log((mu + 1) / area), mu))); print(filas[-1])
pd.DataFrame(filas).to_csv(V / "comparacion_depurados.csv", index=False)
