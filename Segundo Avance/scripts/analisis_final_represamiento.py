# Análisis para el artículo final:
#  A. Modelos de cuenca en secuencia: cada modelo usa solo las variables que fueron significativas en el anterior
#     (logística de puntos -> BN -> SAR -> SDM -> BYM). Se compara cada modelo depurado con el completo.
#  B. Del evento al cauce: regresión logística de "llega al cauce" con los 2 144 eventos revisados a mano
#     (Llega = Si / No), también con depuración de variables.
#  C. Potencial de represamiento por cuenca: eventos que llegan (observados o predichos) en valles estrechos,
#     y contraste con los represamientos conocidos.
# Salidas: salidas/final/*.csv y datos para el BYM depurado (lo corre bym_depurado.R)
import pathlib, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, geopandas as gpd
import statsmodels.api as sm
from libpysal import weights
import spreg
from esda.moran import Moran
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

B = pathlib.Path(r"D:\Maestria\Avance2"); S = B / "salidas"; O = S / "final"; O.mkdir(exist_ok=True)
NOM = {"Pct_conect": "IC (conectividad)", "log_Vf": "log Vf", "Z_media_m": "Elevación", "Integral_Hipsometrica": "Int. hipsométrica",
       "Densidad_Drenaje_Dd": "Dens. de drenaje", "Curv_Plano_media": "Curvatura en planta", "Lluvia_media_anual_mm": "Lluvia media",
       "Anomalia_lluvia_pct": "Anomalía de lluvia", "Dist_falla_km": "Dist. a falla", "Dens_vias": "Vías", "Geo_Ignea": "Ígnea",
       "Geo_Metamorfica": "Metamórfica"}
VARS = list(NOM)

# ---------------- A. secuencia de modelos de cuenca ------------------------------------------
c = gpd.read_file(S / "cuencas_modelos.gpkg")
d = pd.read_csv(S / "car" / "car_datos.csv")                     # mismas 2 384 cuencas, variables estandarizadas
assert len(c) == len(d) and np.allclose(c.n_mm.values, d.n_mm.values)
d["log_tasa"] = np.log((d.n_mm + 1) / d.Area_km2)
cent = c.copy(); cent["geometry"] = c.representative_point()
w = weights.KNN.from_dataframe(cent, k=6); w.transform = "r"

filas, pasos = [], []
def registra(modelo, nombres, coef, p, criterio, moran_res, n_vars):
    for v, b, pv in zip(nombres, coef, p):
        filas.append({"modelo": modelo, "variable": v, "coef": b, "p": pv, "sig": pv < 0.05})
    pasos.append({"modelo": modelo, "n_variables": n_vars, "criterio": criterio, "moran_residuos": moran_res})

# paso 1: logística de puntos (ya ajustada en 06_puntos_binomial; se leen sus p)
lg = pd.read_csv(S / "binomial_puntos_coeficientes.csv", index_col=0)
mapa_lg = {"IC (punto)": "Pct_conect", "log Vf (cuenca)": "log_Vf", "Elevación (punto)": "Z_media_m",
           "Int. hipsométrica (cuenca)": "Integral_Hipsometrica", "Dens. drenaje (cuenca)": "Densidad_Drenaje_Dd",
           "Curv. en planta (cuenca)": "Curv_Plano_media", "Lluvia media (cuenca)": "Lluvia_media_anual_mm",
           "Anomalía lluvia (cuenca)": "Anomalia_lluvia_pct", "Dist. a falla (punto)": "Dist_falla_km",
           "Dist. a vía (punto)": "Dens_vias", "Ígnea (punto)": "Geo_Ignea", "Metamórfica (punto)": "Geo_Metamorfica"}
v1 = [mapa_lg[k] for k in lg.index if k in mapa_lg]
registra("1. Logística (puntos)", v1, [lg.loc[k, "β"] for k in lg.index if k in mapa_lg],
         [lg.loc[k, "p"] for k in lg.index if k in mapa_lg], "AUC bloques 0.73", np.nan, len(lg) - 1)   # incluye la pendiente, excluida en cuencas por colinealidad con el IC
sobrev = [v for v in v1 if lg.loc[[k for k in mapa_lg if mapa_lg[k] == v][0], "p"] < 0.05]

def nb(vs):
    X = sm.add_constant(d[vs]); m = sm.GLM(d.n_mm, X, family=sm.families.NegativeBinomial(alpha=1.55),
                                          offset=np.log(d.Area_km2)).fit()
    r = (d.n_mm - m.mu) / np.sqrt(m.mu + 1.55 * m.mu ** 2)
    return m, Moran(r.values, w, permutations=999)
m, mi = nb(sobrev); mc, _ = nb(VARS)
registra("2. Binomial negativa", sobrev, m.params[1:], m.pvalues[1:], f"AIC {m.aic:.0f} (completo {mc.aic:.0f})", mi.I, len(sobrev))
sobrev = [v for v in sobrev if m.pvalues[v] < 0.05]

def sar(vs, durbin=False):
    X = d[vs].values
    if durbin: X = np.hstack([X, weights.lag_spatial(w, X)])
    nx = vs + (["W_" + v for v in vs] if durbin else [])
    r = spreg.ML_Lag(d[["log_tasa"]].values, X, w=w, method="LU", name_x=nx)
    p = np.array([z[1] for z in r.z_stat])[1:len(nx) + 1]
    mi = Moran(np.asarray(r.u).ravel(), w, permutations=999)
    return r, p, mi
r, p, mi = sar(sobrev); rc, _, _ = sar(VARS)
registra("3. SAR", sobrev, np.asarray(r.betas).ravel()[1:len(sobrev) + 1], p, f"AIC {r.aic:.0f} (completo {rc.aic:.0f}); ρ = {r.rho:.2f}", mi.I, len(sobrev))
sobrev = [v for v, pv in zip(sobrev, p) if pv < 0.05]

r, p, mi = sar(sobrev, durbin=True); rc, _, _ = sar(VARS, durbin=True)
k = len(sobrev)
registra("4. SDM", sobrev, np.asarray(r.betas).ravel()[1:k + 1], p[:k], f"AIC {r.aic:.0f} (completo {rc.aic:.0f}); ρ = {r.rho:.2f}", mi.I, k)
for v, b, pv in zip(sobrev, np.asarray(r.betas).ravel()[k + 1:2 * k + 1], p[k:2 * k]):
    filas.append({"modelo": "4. SDM (vecinas)", "variable": v, "coef": b, "p": pv, "sig": pv < 0.05})
sdm_sobrev = [v for v, pv in zip(sobrev, p[:k]) if pv < 0.05]
json.dump({"bym_vars": sobrev, "sdm_sobrev": sdm_sobrev}, open(O / "vars_bym.json", "w"))

pd.DataFrame(filas).to_csv(O / "secuencia_coeficientes.csv", index=False)
pd.DataFrame(pasos).to_csv(O / "secuencia_pasos.csv", index=False)
print("== Secuencia de modelos"); print(pd.DataFrame(pasos).to_string())
t = pd.DataFrame(filas).assign(signo=lambda x: np.where(~x.sig, "ns", np.where(x.coef > 0, "+", "−")))
print(t.pivot_table(index="variable", columns="modelo", values="signo", aggfunc="first").rename(index=NOM).to_string())

# ---------------- B. del evento al cauce ------------------------------------------------------
ev = gpd.read_file(B / "Avance2.gdb", layer="MenM_puntos").to_crs(c.crs)
ev["L"] = ev["Llega"].astype(str).str.strip()
ev["log_area"] = np.log(ev.Area_m2.clip(lower=1))
ev["log_dist_rio"] = np.log1p(ev.Dist_O4_m)
ev["orden"] = ev.Orden_auto.astype(float)
j = gpd.sjoin(ev, c[["ID_Salida", "geometry"]], predicate="within", how="left").drop(columns="index_right")
j = j[~j.index.duplicated()]
cu = c.set_index("ID_Salida")
for v in ["log_Vf", "Pct_conect", "Pend_media_grados", "Lluvia_media_anual_mm"]:
    j[v] = j.ID_Salida.map(cu[v])
EVV = {"log_area": "log área del evento", "ICA_max": "IC máximo del evento", "orden": "Orden del cauce cercano",
       "log_dist_rio": "log dist. al río principal"}
CUV = {"log_Vf": "log Vf de la cuenca", "Pct_conect": "% conectado de la cuenca", "Pend_media_grados": "Pendiente media cuenca",
       "Lluvia_media_anual_mm": "Lluvia media cuenca"}
rev = j[j.L.isin(["Si", "No"])].dropna(subset=list(EVV)).copy(); rev["y"] = (rev.L == "Si").astype(int)

def logit_cv(df, vs):
    Z = (df[vs] - df[vs].mean()) / df[vs].std()
    m = sm.Logit(df.y, sm.add_constant(Z)).fit(disp=0)
    auc = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(Z, df.y):
        mm = sm.Logit(df.y.iloc[tr], sm.add_constant(Z.iloc[tr])).fit(disp=0)
        auc.append(roc_auc_score(df.y.iloc[te], mm.predict(sm.add_constant(Z.iloc[te], has_constant="add"))))
    return m, np.mean(auc), np.std(auc), Z
res_b = []
# B1: todos los revisados, variables del evento
vs = list(EVV); m1, a1, s1, _ = logit_cv(rev, vs)
vs1 = [v for v in vs if m1.pvalues[v] < 0.05]; m1d, a1d, s1d, _ = logit_cv(rev, vs1)
# B2: revisados dentro de las cuencas, variables del evento depuradas + variables de la cuenca
rc2 = rev.dropna(subset=list(CUV)).copy()
vs2 = vs1 + list(CUV); m2, a2, s2, _ = logit_cv(rc2, vs2)
vs2d = [v for v in vs2 if m2.pvalues[v] < 0.05]; m2d, a2d, s2d, _ = logit_cv(rc2, vs2d)
for nombre, m_, a_, s_, n_ in [("B1 completo (eventos)", m1, a1, s1, len(rev)), ("B1 depurado", m1d, a1d, s1d, len(rev)),
                               ("B2 completo (+cuenca)", m2, a2, s2, len(rc2)), ("B2 depurado", m2d, a2d, s2d, len(rc2))]:
    for v in m_.params.index[1:]:
        res_b.append({"modelo": nombre, "variable": {**EVV, **CUV}[v], "OR": np.exp(m_.params[v]), "p": m_.pvalues[v],
                      "AUC_cv": a_, "AUC_sd": s_, "AIC": m_.aic, "n": n_, "n_si": int(m_.model.endog.sum())})
pd.DataFrame(res_b).to_csv(O / "llega_cauce_logit.csv", index=False)
print("\n== Llega al cauce"); print(pd.DataFrame(res_b).round(3).to_string())

# predicción con el modelo de eventos depurado (B1) para todos los eventos
Zall = (j[vs1] - rev[vs1].mean()) / rev[vs1].std()
j["p_llega"] = m1d.predict(sm.add_constant(Zall, has_constant="add"))
j["llega_final"] = np.where(j.L == "Si", 1, np.where(j.L == "No", 0, (j.p_llega >= 0.5).astype(int)))

# ---------------- C. potencial de represamiento por cuenca -----------------------------------
dentro = j[j.ID_Salida.notna()]
agg = dentro.groupby("ID_Salida").agg(n_llega=("llega_final", "sum"), area_llega=("Area_m2", lambda s: s[dentro.loc[s.index, "llega_final"] == 1].sum()))
c2 = c.drop(columns="n_llega").set_index("ID_Salida").join(agg).fillna({"n_llega": 0, "area_llega": 0})
q_vf = c2.log_Vf.quantile(1 / 3)
c2["valle_estrecho"] = c2.log_Vf <= q_vf
c2["candidata"] = c2.valle_estrecho & (c2.n_llega >= 1)
c2["indice"] = np.where(c2.valle_estrecho, c2.area_llega, 0)
print(f"\nCuencas en valle estrecho (tercil inferior de Vf): {c2.valle_estrecho.sum()}; candidatas (≥1 evento que llega): {c2.candidata.sum()}")
print("Eventos que llegan al cauce (obs.+pred.) dentro de cuencas:", int(dentro.llega_final.sum()), "de", len(dentro))

rep = gpd.read_file(r"D:\Maestria\Zona_Estudio_Organizada\zona_estudio_organizada.gpkg", layer="represamientos").to_crs(c.crs)
rep = rep[rep.En_area_estudio == 1]
cand = c2[c2.candidata].reset_index().set_geometry("geometry")
rj = gpd.sjoin(rep[["Name", "geometry"]], c2.reset_index()[["ID_Salida", "candidata", "valle_estrecho", "n_llega", "n_mm", "geometry"]].set_geometry("geometry"), predicate="within", how="left")
rj["dist_candidata_km"] = [cand.distance(g).min() / 1000 for g in rj.geometry]
# referencia: distancia esperada desde puntos al azar dentro de las cuencas
pts = gpd.GeoSeries(c.sample_points(1, rng=42).explode(index_parts=False).values, crs=c.crs).sample(500, random_state=42)
d_azar = np.array([cand.distance(g).min() / 1000 for g in pts])
print(rj[["Name", "ID_Salida", "valle_estrecho", "candidata", "n_llega", "n_mm", "dist_candidata_km"]].to_string())
print(f"Distancia mediana a una cuenca candidata: represamientos {rj.dist_candidata_km.median():.1f} km vs puntos al azar {np.median(d_azar):.1f} km")
rj.drop(columns="geometry").to_csv(O / "represamientos_vs_candidatas.csv", index=False)
c2[["n_llega", "area_llega", "valle_estrecho", "candidata", "indice", "log_Vf", "n_mm", "geometry"]].reset_index().to_file(O / "cuencas_potencial.gpkg")
json.dump({"q_vf_log": float(q_vf), "n_estrecho": int(c2.valle_estrecho.sum()), "n_candidatas": int(c2.candidata.sum()),
           "n_llega_dentro": int(dentro.llega_final.sum()), "n_dentro": int(len(dentro)),
           "dist_rep_mediana": float(rj.dist_candidata_km.median()), "dist_azar_mediana": float(np.median(d_azar)),
           "rep_en_estrecho": int(rj.valle_estrecho.fillna(False).sum()), "rep_en_candidata": int(rj.candidata.fillna(False).sum())},
          open(O / "resumen_potencial.json", "w"), indent=1)
print("ok")
