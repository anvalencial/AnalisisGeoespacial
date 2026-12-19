# MGWR (cap. 13 del libro): un ancho de banda por variable. Misma especificación que la GWR del notebook 08.
#   python mgwr_fondo.py  ->  salidas/mejoras/mgwr_anchos.csv y mgwr_coeficientes.csv
import sys, pathlib, time
import numpy as np, pandas as pd, geopandas as gpd
from mgwr.sel_bw import Sel_BW
from mgwr.gwr import MGWR
S = pathlib.Path(r"D:\Maestria\Avance2\salidas"); OUT = S / "mejoras"; OUT.mkdir(exist_ok=True)
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]
cu = gpd.read_file(S / "cuencas_tabla.gpkg"); cu["log_Vf"] = np.log(cu["Vf_mediana"])
d = cu.dropna(subset=VARS).reset_index(drop=True)
cont = [v for v in VARS if not v.startswith("Geo_") and v != "Dens_vias"]
Z = d[cont].astype(float); Z = (Z - Z.mean()) / Z.std()
y = np.log((d["n_mm"] + 1) / d["Area_km2"]).values[:, None]; y = (y - y.mean()) / y.std()
p = d.geometry.representative_point(); coords = list(zip(p.x, p.y))
t = time.time()
sel = Sel_BW(coords, y, Z.values, multi=True, kernel="bisquare", fixed=False)
sel.search(multi_bw_min=[100], tol_multi=1e-4, verbose=True)
r = MGWR(coords, y, Z.values, sel, kernel="bisquare", fixed=False).fit()
filt = r.filter_tvals()
pd.DataFrame({"variable": ["Intercepto"] + cont, "ancho_banda_vecinas": sel.bw[0]}).to_csv(OUT / "mgwr_anchos.csv", index=False)
co = pd.DataFrame(r.params, columns=["b_Intercepto"] + [f"b_{c}" for c in cont])
for j, c in enumerate(["Intercepto"] + cont): co[f"sig_{c}"] = filt[:, j] != 0
co["ID_Salida"] = d["ID_Salida"].values   # mgwr no calcula R² local con varios anchos
co.to_csv(OUT / "mgwr_coeficientes.csv", index=False)
print(f"MGWR listo en {(time.time()-t)/60:.0f} min | AICc {r.aicc:.1f}")
print(pd.read_csv(OUT / "mgwr_anchos.csv"))
