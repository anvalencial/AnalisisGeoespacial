# Paso 1 del proyecto de ArcMap: escribe la geodatabase Mapas_segundo_avance.gdb con todas las capas de los mapas
# con los campos ya listos para simbolizar (clases en texto, resultados de los modelos, coeficientes de la GWR).
# El paso 2 (proyecto_mapas_arcmap.py, con el Python de ArcMap) las importa a una geodatabase y arma el .mxd.
#   python proyecto_mapas_datos.py  ->  proyecto_mapas/paso/capas.gpkg y proyecto_mapas/raster/*.tif
import os, sys, shutil, pathlib, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, geopandas as gpd

BASE = pathlib.Path(r"D:\Maestria\Avance2")
SAL = BASE / "salidas"; GDB = str(BASE / "Avance2.gdb")
PROY = BASE / "proyecto_mapas"; PASO = PROY / "paso"; RAS = PROY / "raster"
for d in (PASO, RAS): d.mkdir(parents=True, exist_ok=True)
GPKG = PROY / "Mapas_segundo_avance.gdb"
if GPKG.exists(): shutil.rmtree(GPKG)
GDBC = r"D:\Maestria\SedInConnect\Calibracion\Calibrado\Cuencas_O3_Morfometria.gdb"
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica", "Geo_Volcanica"]

zona = gpd.read_file(GDB, layer="zona_estudio"); CRS = zona.crs; U = zona.union_all()
capas = []
def guardar(gdf, nombre):
    gdf = gdf.to_crs(CRS)
    gdf.to_file(GPKG, layer=nombre, driver="OpenFileGDB")
    capas.append(nombre); print(f"ok {nombre}: {len(gdf):,} elementos, {len(gdf.columns) - 1} campos")

def clases(s, cortes, fmt="{:g}"):
    """Texto de clase con los mismos cortes de los mapas PNG (el primer corte es el mínimo)."""
    etq = [f"{fmt.format(cortes[i])} – {fmt.format(cortes[i + 1])}" for i in range(len(cortes) - 1)]
    return pd.cut(s, cortes, labels=etq, include_lowest=True).astype(str).replace("nan", "Sin dato")

# ---------------- Base ----------------
guardar(zona, "B01_zona_estudio")
todas = gpd.read_file(GDBC, layer="Cuencas_O3_Morfometria").to_crs(CRS)
todas = todas[todas.representative_point().within(U)].copy()
def torr(s):
    s = s.astype(str).str.lower()
    return np.where(s.str.contains("flujo"), "Alta · flujo de detritos",
                    np.where(s.str.contains("inundaci"), "Media · inundación de detritos", "Baja · creciente"))
sel = gpd.read_file(GDBC, layer="Cuencas_O3_Conectadas_Torrenciales").to_crs(CRS)
sel = sel[sel.representative_point().within(U)].copy()
ids_sel = set(sel["ID_Salida"])
b2 = todas[["ID_Salida", "Area_km2", "Indice_Melton", "Long_Cuenca_km", "A_Wil060", "Conectiv", "Pct_conect", "geometry"]].copy()
b2["Torrencialidad"] = torr(b2["A_Wil060"]); b2["Seleccionada"] = np.where(b2.ID_Salida.isin(ids_sel), "Sí", "No")
guardar(b2, "B02_cuencas_orden3_torrencialidad")
b3 = sel[["ID_Salida", "Area_km2", "Indice_Melton", "A_Wil060", "Conectiv", "Pct_conect", "geometry"]].copy()
b3["Torrencialidad"] = np.where(torr(b3["A_Wil060"]) == "Alta · flujo de detritos", "Alta", "Media")
b3["Conectividad"] = np.where(b3["Conectiv"].astype(str).str.contains("Muy alta"), "Muy alta", "Alta")
b3["Torr_Conect"] = "Torrencialidad " + b3.Torrencialidad.str.lower() + " · conectividad " + b3.Conectividad.str.lower()
guardar(b3, "B03_cuencas_seleccionadas")
guardar(gpd.read_file(BASE / "raster" / "rios_mapa.gpkg"), "B04_rios")

# ---------------- Puntos ----------------
ev = gpd.read_file(SAL / "eventos_clusters.gpkg")
ev["Llega_cauce"] = ev["Pre_etiq"].map({"Probable Si": "Sí", "Probable No": "No"}).fillna("Sin dato")
ev["Foco_HDBSCAN"] = np.where(ev["hdbscan"] >= 0, "Foco " + (ev["hdbscan"] + 1).astype(str), "Ruido")
ev["Region_kmeans"] = "R" + ev["kmeans"].astype(str)
guardar(ev, "P01_eventos")
malla = gpd.read_file(SAL / "binomial_malla_prob.gpkg")
guardar(malla, "P02_malla_probabilidad_logistica")

# ---------------- Áreas ----------------
cu = gpd.read_file(SAL / "cuencas_tabla.gpkg")
cu["log_Vf"] = np.log(cu["Vf_mediana"]); cu["Tasa_eventos_km2"] = cu["n_mm"] / cu["Area_km2"]
cu["Clase_n_eventos"] = clases(cu["n_mm"], [0, 0.5, 2, 5, 10, 25, cu.n_mm.max()], "{:.0f}").replace({"0 – 0": "0", "0 – 2": "1 – 2"})
cu["Clase_densidad"] = clases(cu["Tasa_eventos_km2"], [0, 1e-9, 0.25, 0.5, 1, 2, cu.Tasa_eventos_km2.max()], "{:.2f}").replace({"0.00 – 0.00": "0"})
guardar(cu, "A01_cuencas_variables")

datos = cu.dropna(subset=VARS).reset_index(drop=True)              # mismo orden que car_datos.csv y la validación
car = pd.read_csv(SAL / "car" / "car_datos.csv")
assert len(car) == len(datos) and np.allclose(car["n_mm"].values, datos["n_mm"].values)
res = datos[["ID_Salida", "Area_km2", "n_mm", "Tasa_eventos_km2", "geometry"]].copy()
res["log_tasa"] = np.log((datos["n_mm"] + 1) / datos["Area_km2"])
mod = gpd.read_file(SAL / "cuencas_modelos.gpkg")[["ID_Salida", "LISA_knn", "res_nb", "mejor_pred", "mejor_res"]]
res = res.merge(mod, on="ID_Salida", how="left").rename(columns={"res_nb": "Residuo_BN", "mejor_pred": "Pred_SDM", "mejor_res": "Residuo_SDM", "LISA_knn": "LISA"})
ef = pd.read_csv(SAL / "car" / "car_efectos.csv")
res["phi_BYM"] = ef["BYM"].values - ef["BYM"].mean()
res["phi_Leroux"] = ef["Leroux"].values
b = pd.read_csv(SAL / "validacion" / "pred_bym.csv.acum")
res["mu_BYM_cv"] = np.nan; res.loc[b.id.values - 1, "mu_BYM_cv"] = b.mu_BYM.values
res["Tasa_BYM_cv"] = res["mu_BYM_cv"] / res["Area_km2"]
res["Prioritaria_BYM"] = np.where(res["Tasa_BYM_cv"] >= res["Tasa_BYM_cv"].quantile(0.8), "Sí (20 % prioritario)", "No")
res["Region"] = "R" + car["region"].astype(int).astype(str)
# GWR: misma especificación que el notebook 08 (variables continuas sin vías, estandarizadas; kernel bicuadrado adaptativo)
from mgwr.sel_bw import Sel_BW
from mgwr.gwr import GWR
cont = [v for v in VARS if not v.startswith("Geo_") and v != "Dens_vias"]
Z = datos[cont].astype(float); Z = (Z - Z.mean()) / Z.std()
yv = res["log_tasa"].values[:, None]; yg = (yv - yv.mean()) / yv.std()
pts = datos.geometry.representative_point(); coords = list(zip(pts.x, pts.y))
bw = Sel_BW(coords, yg, Z.values, kernel="bisquare", fixed=False).search(bw_min=100)
g = GWR(coords, yg, Z.values, bw, kernel="bisquare", fixed=False).fit()
filt = g.filter_tvals()
for v, corto in [("Pct_conect", "IC"), ("log_Vf", "logVf"), ("Lluvia_media_anual_mm", "Lluvia"), ("Z_media_m", "Elev")]:
    j = cont.index(v) + 1
    res[f"GWR_b_{corto}"] = g.params[:, j]
    res[f"GWR_sig_{corto}"] = np.where(filt[:, j] != 0, "Significativo", "No significativo")
res["GWR_R2_local"] = g.localR2.ravel()
print(f"GWR: ancho de banda {bw:.0f} vecinas, R² {g.R2:.3f}")
guardar(res, "A02_cuencas_resultados")

# ---------------- Superficies ----------------
sit = cu[["ID_Salida", "Anomalia_lluvia_pct", "Lluvia_media_anual_mm", "geometry"]].copy()
sit["geometry"] = sit.geometry.centroid
guardar(sit, "S01_sitios_anomalia")
guardar(gpd.read_file(SAL / "superficie_anomalia_kriging.gpkg"), "S02_superficie_kriging")
est = gpd.read_file(BASE / "lluvia" / "ideam_estaciones.gpkg").to_crs(CRS)
est = est[est.within(U)].copy()
usar = set(pd.read_csv(SAL / "ideam_vs_chirps.csv")["codigoestacion"].astype(int))
est["Utilizable"] = np.where(est["codigoestacion"].astype(int).isin(usar), "Sí", "No")
guardar(est, "S03_estaciones_ideam")

# ---------------- Rásteres ----------------
import rasterio
shutil.copy(BASE / "raster" / "dtm_200m.tif", RAS / "dtm_200m.tif")
with rasterio.open(RAS / "dtm_200m.tif") as r:               # sombreado (azimut 315°, altura 45°), como el de los mapas
    z = r.read(1, masked=True).astype(float).filled(np.nan); perfil = r.profile; dx, dy = r.res
gy, gx = np.gradient(z * 1.5, dy, dx)
pend = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
az, alt = np.radians(315), np.radians(45)
hs = np.sin(alt) * np.cos(pend) + np.cos(alt) * np.sin(pend) * np.cos(az - asp)
hs = np.where(np.isfinite(hs), np.clip(hs, 0, 1) * 255, 0).astype("uint8")
perfil.update(dtype="uint8", nodata=0, count=1, compress="deflate")
with rasterio.open(RAS / "sombreado_200m.tif", "w", **perfil) as o:
    o.write(hs, 1)
for f in ["kde_5km.tif", "kde_Silverman.tif", "ic_250m.tif"]:
    shutil.copy(SAL / f, RAS / f)
print("Rásteres:", sorted(p.name for p in RAS.glob("*.tif")))
(PASO / "capas.txt").write_text("\n".join(capas), encoding="utf-8")
print(f"\n{len(capas)} capas en {GPKG}")
