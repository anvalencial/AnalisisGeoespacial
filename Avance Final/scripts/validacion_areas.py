# Validación cruzada espacial de los modelos de áreas (BN, OLS, SAR, SDM; el BYM va en validacion_bym.R)
# Bloques de 20 km (como la logística) repartidos en 10 particiones. Cada cuenca se predice
# con un modelo ajustado sin su partición.
#   python validacion_areas.py            -> escribe salidas/validacion/ (particiones y predicciones)
import pathlib, warnings
import numpy as np, pandas as pd, geopandas as gpd
import statsmodels.api as sm
import spreg
from libpysal import weights
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
SALIDAS = pathlib.Path(r"D:\Maestria\Avance2\salidas")
OUT = SALIDAS / "validacion"; OUT.mkdir(exist_ok=True)
BLOQUE_M, K, SEMILLA = 20_000, 10, 42

# --- mismos datos que 05_areas y 08_car_gwr ------------------------------------------------
tabla = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg")
tabla["log_Vf"] = np.log(tabla["Vf_mediana"])
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]
datos = tabla.dropna(subset=VARS).reset_index(drop=True)
continuas = [v for v in VARS if not v.startswith("Geo_")]
Z = datos[VARS].astype(float).copy()
Z[continuas] = (Z[continuas] - Z[continuas].mean()) / Z[continuas].std()
X = Z.values
n_obs = datos["n_mm"].astype(int).values
area = datos["Area_km2"].values
y = np.log((n_obs + 1) / area)
pts = datos.geometry.representative_point()
xy = np.column_stack([pts.x, pts.y])
N = len(datos)

# comprobar que coincide con lo que usa R
car = pd.read_csv(SALIDAS / "car" / "car_datos.csv")
assert len(car) == N and np.allclose(car[VARS].values, X) and (car.n_mm.values == n_obs).all()

# --- particiones por bloques de 20 km ---------------------------------------------------------
bx = np.floor((xy[:, 0] - xy[:, 0].min()) / BLOQUE_M).astype(int)
by = np.floor((xy[:, 1] - xy[:, 1].min()) / BLOQUE_M).astype(int)
bloque = pd.factorize(pd.Series(bx).astype(str) + "_" + pd.Series(by).astype(str))[0]
rng = np.random.default_rng(SEMILLA)
orden = rng.permutation(bloque.max() + 1)
fold = (orden[bloque] % K) + 1
pd.DataFrame({"fold": fold}).to_csv(OUT / "particiones.csv", index=False)
print(f"{N} cuencas, {bloque.max() + 1} bloques de 20 km, {K} particiones "
      f"({pd.Series(fold).value_counts().min()}–{pd.Series(fold).value_counts().max()} cuencas cada una)")

# W completa (KNN-6 estandarizada por filas): se usa para WX y para predecir
W_full = weights.KNN.from_array(xy, k=6); W_full.transform = "r"
Wd = W_full.sparse.toarray()
WX_full = Wd @ X

pred = {m: np.full(N, np.nan) for m in ["BN", "OLS", "SAR", "SDM"]}   # predicciones en log tasa
pred_mu = {m: np.full(N, np.nan) for m in pred}                       # predicciones en conteo

for k in range(1, K + 1):
    te = fold == k; tr = ~te
    Xtr, ytr = X[tr], y[tr]
    # BN (conteo, offset log área)
    bn = sm.GLM(n_obs[tr], sm.add_constant(Xtr), family=sm.families.NegativeBinomial(alpha=1.55),
                offset=np.log(area[tr])).fit()
    mu = bn.predict(sm.add_constant(X[te], has_constant="add"), offset=np.log(area[te]))
    pred_mu["BN"][te] = mu; pred["BN"][te] = np.log((mu + 1) / area[te])
    # W solo entre cuencas de entrenamiento
    Wtr = weights.KNN.from_array(xy[tr], k=6); Wtr.transform = "r"
    # OLS
    ols = spreg.OLS(ytr[:, None], Xtr)
    pred["OLS"][te] = np.column_stack([np.ones(te.sum()), X[te]]) @ ols.betas.ravel()
    # SAR y SDM: ŷ_O = (I − ρ W_OO)⁻¹ [ρ W_OT y_T + X_O β (+ (WX)_O θ)]
    # usa la respuesta observada de las vecinas de entrenamiento, como el CAR
    for nombre, slx in [("SAR", 0), ("SDM", 1)]:
        m = spreg.ML_Lag(ytr[:, None], Xtr, w=Wtr, slx_lags=slx, method="LU")
        b = m.betas.ravel(); rho = b[-1]
        p = X.shape[1]
        tend = np.column_stack([np.ones(te.sum()), X[te]]) @ b[:p + 1]
        if slx:
            tend += WX_full[te] @ b[p + 1:2 * p + 1]
        W_OO = Wd[np.ix_(te, te)]; W_OT = Wd[np.ix_(te, tr)]
        rhs = rho * (W_OT @ ytr) + tend
        pred[nombre][te] = np.linalg.solve(np.eye(te.sum()) - rho * W_OO, rhs)
    print(f"partición {k}: {te.sum()} cuencas, ρ SDM = {rho:.2f}")

for m in ["OLS", "SAR", "SDM"]:
    pred_mu[m] = np.clip(np.exp(pred[m]) * area - 1, 0, None)
pd.DataFrame({**{f"ylog_{m}": v for m, v in pred.items()}, **{f"mu_{m}": v for m, v in pred_mu.items()},
              "n_obs": n_obs, "area": area, "fold": fold}).to_csv(OUT / "pred_python.csv", index=False)
print("Listo: salidas/validacion/pred_python.csv")
