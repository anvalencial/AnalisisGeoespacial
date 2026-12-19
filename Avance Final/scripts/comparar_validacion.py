# Compara los modelos de áreas en las cuencas que no vieron (validación cruzada espacial)
import pathlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr

V = pathlib.Path(r"D:\Maestria\Avance2\salidas\validacion")
p = pd.read_csv(V / "pred_python.csv")
modelos = ["OLS", "BN", "SAR", "SDM"]
acum = V / "pred_bym.csv.acum"
if acum.exists():
    b = pd.read_csv(acum)
    p["mu_BYM"] = np.nan
    p.loc[b.id.values - 1, "mu_BYM"] = b.mu_BYM.values
    p["ylog_BYM"] = np.log((p.mu_BYM + 1) / p.area)
    modelos.append("BYM")
    print(f"BYM: {b.fold.nunique()} de 10 particiones")

y = np.log((p.n_obs + 1) / p.area)
tasa = p.n_obs / p.area
filas = []
for m in modelos:
    ok = p[f"ylog_{m}"].notna()
    yo, yp = y[ok], p.loc[ok, f"ylog_{m}"]
    # captura: % de los eventos en el 20 % de cuencas con mayor tasa predicha (prioridad)
    orden = (p.loc[ok, f"mu_{m}"] / p.loc[ok, "area"]).rank(ascending=False, method="first")
    top = orden <= 0.2 * ok.sum()
    filas.append({"Modelo": m, "Cuencas": int(ok.sum()),
                  "RMSE log tasa": np.sqrt(np.mean((yo - yp) ** 2)),
                  "R² fuera de muestra": 1 - np.sum((yo - yp) ** 2) / np.sum((yo - yo.mean()) ** 2),
                  "Spearman tasa": spearmanr(tasa[ok], p.loc[ok, f"mu_{m}"] / p.loc[ok, "area"]).statistic,
                  "Captura 20 % (%)": 100 * p.loc[ok][top].n_obs.sum() / p.loc[ok].n_obs.sum(),
                  "MAE conteo": np.mean(np.abs(p.loc[ok, "n_obs"] - p.loc[ok, f"mu_{m}"]))})
t = pd.DataFrame(filas).round(3)
print(t.to_string(index=False))
t.to_csv(V / "comparacion_validacion.csv", index=False)
