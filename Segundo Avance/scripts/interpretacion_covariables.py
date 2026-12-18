# Cifras observadas para interpretar las covariables: densidad de eventos por cuartiles de cada variable en las cuencas,
# y porcentaje de eventos revisados que llegan al cauce por terciles. Output completo de la logística de llegada al cauce.
#   python interpretacion_covariables.py  ->  salidas/final/interpretacion_*.csv, output_llega.csv
import pathlib, numpy as np, pandas as pd, geopandas as gpd, statsmodels.api as sm
B = pathlib.Path(r"D:\Maestria\Avance2"); S = B / "salidas"; O = S / "final"
c = gpd.read_file(S / "cuencas_tabla.gpkg"); c["Geo"] = np.select([c.Geo_Ignea == 1, c.Geo_Metamorfica == 1], ["Ígnea", "Metamórfica"], "Sedimentaria")
F = []
def dens(v, gr):
    t = c.groupby(gr, observed=True).agg(n=("n_mm", "sum"), a=("Area_km2", "sum"), cuencas=("n_mm", "size")); t["dens"] = t.n / t.a
    for i, r in t.iterrows(): F.append((v, str(i), int(r.cuencas), int(r.n), round(r.dens, 3)))
for v in ["Pct_conect", "Vf_mediana", "Z_media_m", "Lluvia_media_anual_mm", "Pend_media_grados", "Anomalia_lluvia_pct"]: dens(v, pd.qcut(c[v], 4))
dens("Geo", c.Geo)
F = pd.DataFrame(F, columns=["variable", "grupo", "cuencas", "eventos", "densidad"]); F.to_csv(O / "interpretacion_densidad.csv", index=False); print(F.to_string())
ev = gpd.read_file(B / "Avance2.gdb", layer="MenM_puntos").to_crs(c.crs); ev["L"] = ev.Llega.astype(str).str.strip()
ev["log_area"] = np.log(ev.Area_m2.clip(lower=1)); ev["log_dist_rio"] = np.log1p(ev.Dist_O4_m); ev["orden"] = ev.Orden_auto.astype(float)
g = gpd.read_file(S / "cuencas_modelos.gpkg"); g = g if "log_Vf" in g else g.assign(log_Vf=np.log(g.Vf_mediana))
j = gpd.sjoin(ev, g[["ID_Salida", "geometry"]], predicate="within", how="left"); j = j[~j.index.duplicated()]; cu = g.set_index("ID_Salida")
for v in ["log_Vf", "Pct_conect", "Pend_media_grados", "Lluvia_media_anual_mm"]: j[v] = j.ID_Salida.map(cu[v])
EV = ["log_area", "ICA_max", "orden", "log_dist_rio"]
r = j[j.L.isin(["Si", "No"])].dropna(subset=EV + ["log_Vf", "Pct_conect", "Pend_media_grados", "Lluvia_media_anual_mm"]).copy(); r["y"] = (r.L == "Si") * 1
vs = EV; X = r[vs]
m = sm.Logit(r.y, sm.add_constant((X - X.mean()) / X.std())).fit(disp=0)
t = pd.DataFrame({"beta": m.params, "ee": m.bse, "z": m.tvalues, "p": m.pvalues, "OR": np.exp(m.params), "inf": np.exp(m.conf_int()[0]), "sup": np.exp(m.conf_int()[1]), "media": X.mean(), "de": X.std()})
t.to_csv(O / "output_llega.csv"); print(t.round(4).to_string()); print(len(r), "ll", m.llf, "pR2", m.prsquared, "AIC", m.aic, r[vs].corr().round(2).to_string())
G = []
for v in vs:
    q = pd.qcut(r[v], 3, duplicates="drop")
    for i, x in r.groupby(q, observed=True): G.append((v, np.exp(i.left) if "log" in v else i.left, np.exp(i.right) if "log" in v else i.right, len(x), round(100 * x.y.mean(), 1)))
G = pd.DataFrame(G, columns=["variable", "desde", "hasta", "n", "pct_llega"]); G.to_csv(O / "interpretacion_llega.csv", index=False); print(G.round(2).to_string())
