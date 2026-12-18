# ¿Se sostiene el efecto de log Vf sobre la llegada al cauce? Con y sin la pendiente de la cuenca, y con errores agrupados por cuenca.
#   python robustez_llegada.py  ->  salidas/final/robustez_llegada.csv
import re, pathlib, numpy as np, pandas as pd, statsmodels.api as sm
src = (pathlib.Path(__file__).parent / "interpretacion_covariables.py").read_text(encoding="utf-8").split("ev = gpd.read_file")[1].split("vs = EV;")[0]
import geopandas as gpd
B = pathlib.Path(r"D:\Maestria\Avance2"); S = B / "salidas"; O = S / "final"; c = gpd.read_file(S / "cuencas_tabla.gpkg")
exec("ev = gpd.read_file" + src)
R = []
for nom, extra in [("solo Vf", ["log_Vf"]), ("eventos + Vf", EV + ["log_Vf"]), ("eventos + pendiente", EV + ["Pend_media_grados"]), ("eventos + Vf + pendiente", EV + ["log_Vf", "Pend_media_grados"]), ("eventos + Vf + pendiente + lluvia + conectado", EV + ["log_Vf", "Pend_media_grados", "Lluvia_media_anual_mm", "Pct_conect"])]:
    X = sm.add_constant((r[extra] - r[extra].mean()) / r[extra].std())
    for se, k in [("clásico", {}), ("agrupado por cuenca", dict(cov_type="cluster", cov_kwds={"groups": r.ID_Salida}))]:
        m = sm.Logit(r.y, X).fit(disp=0, **k)
        for v in ["log_Vf", "Pend_media_grados"]:
            if v in extra: R.append((nom, se, v, np.exp(m.params[v]), *np.exp(m.conf_int().loc[v]), m.pvalues[v], m.aic))
R = pd.DataFrame(R, columns=["modelo", "errores", "variable", "OR", "inf", "sup", "p", "AIC"]); R.to_csv(O / "robustez_llegada.csv", index=False); print(R.round(4).to_string()); print(r.ID_Salida.nunique(), "cuencas", pd.crosstab(r.orden, r.y))
X = sm.add_constant((r[EV] - r[EV].mean()) / r[EV].std()); print("AIC solo eventos", sm.Logit(r.y, X).fit(disp=0).aic)
p = gpd.read_file(O / "cuencas_potencial.gpkg"); q = p.valle_estrecho.astype(bool); n_, l_ = p.n_mm, p.n_llega
print("valle estrecho: % de todos los eventos", n_[q].sum() / n_.sum(), "| % de los que llegan", l_[q].sum() / l_.sum(), "| tasa de llegada estrecho/resto", l_[q].sum() / n_[q].sum(), l_[~q].sum() / n_[~q].sum(), "| % área", p.area[q].sum() / p.area.sum())
for v in EV:   # ¿cada variable del evento se sostiene sola y con las demás?
    m = sm.Logit(r.y, sm.add_constant((r[v] - r[v].mean()) / r[v].std())).fit(disp=0); print(v, "sola OR", round(np.exp(m.params[v]), 2), "p", round(m.pvalues[v], 4))
vs = EV; X = sm.add_constant((r[vs] - r[vs].mean()) / r[vs].std()); m = sm.Logit(r.y, X).fit(disp=0); print(m.summary())
a = []; from sklearn.model_selection import GroupKFold, StratifiedKFold; from sklearn.metrics import roc_auc_score
for nom, vs in [("eventos", EV), ("eventos+Vf+pend", EV + ["log_Vf", "Pend_media_grados"])]:
    X = sm.add_constant((r[vs] - r[vs].mean()) / r[vs].std()); o = [np.nan] * 0; pr = np.zeros(len(r))
    for s in range(20):
        u = r.ID_Salida.unique(); f = dict(zip(u, np.random.default_rng(s).integers(0, 5, len(u)))); k = r.ID_Salida.map(f).values
        for i in range(5): pr[k == i] = sm.Logit(r.y[k != i], X[k != i]).fit(disp=0).predict(X[k == i])
        o.append(roc_auc_score(r.y, pr))
    print(nom, "AUC por cuencas", np.mean(o).round(3), np.std(o).round(3))
