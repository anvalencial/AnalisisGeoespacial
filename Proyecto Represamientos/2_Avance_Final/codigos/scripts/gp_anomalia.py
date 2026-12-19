# Proceso gaussiano (GP) para la anomalía de lluvia 2025–2026, comparado con el kriging del notebook 07.
#   Mismos sitios (centroides de cuenca), mismas unidades (km) y la MISMA validación cruzada
#   (KFold de 10 particiones, random_state=42), para que el RMSE sea comparable con salidas/superficies_validacion.csv.
#
#   Tres GP:
#     GP-Matérn          kernel Matérn (ν = 1.5) + ruido            ≈ kriging ordinario
#     GP-regional+local  kernel RBF largo + Matérn corto + ruido     dos escalas a la vez
#     GP-elevación       kernel Matérn con x, y y elevación (ARD)    ≈ kriging universal con deriva
#
#   Diferencia con kriging: los parámetros del kernel (meseta, alcance, pepita) se estiman por máxima
#   verosimilitud con todos los datos, no ajustando una curva al variograma experimental.
#
#   python gp_anomalia.py  ->  salidas/gp/*.csv, salidas/gp/superficie_anomalia_gp.gpkg,
#                              figuras/s07_gp_superficie.png, figuras/s08_gp_validacion.png
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)
import warnings; warnings.filterwarnings("ignore")
import shapely, rasterio
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, RBF, WhiteKernel
from sklearn.model_selection import KFold

OUT = SALIDAS / "gp"; OUT.mkdir(parents=True, exist_ok=True)
zona = gpd.read_file(GDB, layer="zona_estudio")
tabla = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg")
BLOQUES_DEM = [l.strip() for l in open(r"D:\Maestria\Avance2\raster\lista_dtm.txt") if l.strip()]

def elevacion_en(xy):
    z = np.full(len(xy), np.nan)
    for ruta in BLOQUES_DEM:
        with rasterio.open(ruta) as src:
            x0b, y0b, x1b, y1b = src.bounds
            sel = np.isnan(z) & (xy[:, 0] > x0b) & (xy[:, 0] < x1b) & (xy[:, 1] > y0b) & (xy[:, 1] < y1b)
            if not sel.any():
                continue
            a = src.read(1).astype(float)
            if src.nodata is not None:
                a[a == src.nodata] = np.nan
            fil, col = rasterio.transform.rowcol(src.transform, xy[sel, 0], xy[sel, 1])
            z[sel] = a[np.asarray(fil), np.asarray(col)]
    return z

# ---------- 1. Datos: igual que el notebook 07 ----------
cen = tabla.geometry.representative_point()
pts = pd.DataFrame({"x": cen.x / 1000, "y": cen.y / 1000, "z": tabla["Anomalia_lluvia_pct"].values,
                    "elev": tabla["Z_media_m"].values}).dropna().reset_index(drop=True)
print(f"{len(pts)} sitios")
ELEV_ESC = 1000.0        # elevación en km, para que quede en escala parecida a x, y

def entradas(df, con_elev):
    cols = [df.x.values, df.y.values] + ([df.elev.values / ELEV_ESC] if con_elev else [])
    return np.column_stack(cols)

KERNELS = {
    "GP-Matérn": (C(30.0, (1e-2, 1e4)) * Matern(length_scale=50.0, length_scale_bounds=(1, 1000), nu=1.5)
                  + WhiteKernel(1.0, (1e-4, 1e2)), False),
    "GP-regional+local": (C(30.0, (1e-2, 1e4)) * RBF(length_scale=150.0, length_scale_bounds=(30, 3000))
                          + C(5.0, (1e-3, 1e3)) * Matern(length_scale=15.0, length_scale_bounds=(1, 100), nu=1.5)
                          + WhiteKernel(1.0, (1e-4, 1e2)), False),
    "GP-elevación": (C(30.0, (1e-2, 1e4)) * Matern(length_scale=[50.0, 50.0, 1.0],
                                                   length_scale_bounds=(1e-2, 1000), nu=1.5)
                     + WhiteKernel(1.0, (1e-4, 1e2)), True),
}

# ---------- 2. Ajuste por máxima verosimilitud con todos los sitios ----------
ajustes, filas_k = {}, []
for nombre, (kern, con_elev) in KERNELS.items():
    t = time.time()
    gp = GaussianProcessRegressor(kernel=kern, normalize_y=True, n_restarts_optimizer=0, random_state=0)
    gp.fit(entradas(pts, con_elev), pts.z.values)
    ajustes[nombre] = gp
    print(f"{nombre}: {gp.kernel_}  | log-verosimilitud {gp.log_marginal_likelihood_value_:.1f} | {time.time() - t:.0f} s")
    filas_k.append(dict(Modelo=nombre, Kernel=str(gp.kernel_), LogVerosimilitud=gp.log_marginal_likelihood_value_))
pd.DataFrame(filas_k).to_csv(OUT / "gp_kernels.csv", index=False)

# ---------- 3. Validación cruzada: la misma del kriging ----------
# Igual que en el kriging (variograma ajustado una vez con todos los datos), los hiperparámetros quedan fijos
# y en cada partición solo se condiciona el GP con el 90 % de los sitios.
pred_cv = {m: np.full(len(pts), np.nan) for m in KERNELS}
sd_cv = {m: np.full(len(pts), np.nan) for m in KERNELS}
for k, (i_e, i_p) in enumerate(KFold(10, shuffle=True, random_state=42).split(pts)):
    for nombre, (kern, con_elev) in KERNELS.items():
        gp = GaussianProcessRegressor(kernel=ajustes[nombre].kernel_, normalize_y=True, optimizer=None)
        gp.fit(entradas(pts.iloc[i_e], con_elev), pts.z.values[i_e])
        m, s = gp.predict(entradas(pts.iloc[i_p], con_elev), return_std=True)
        pred_cv[nombre][i_p], sd_cv[nombre][i_p] = m, s
filas = []
for nombre, p in pred_cv.items():
    e = p - pts.z.values
    dentro95 = np.mean(np.abs(e) <= 1.96 * sd_cv[nombre])          # ¿la incertidumbre es honesta?
    filas.append(dict(Metodo=nombre, RMSE=np.sqrt(np.mean(e ** 2)), MAE=np.mean(np.abs(e)), Sesgo=e.mean(),
                      R2=1 - np.sum(e ** 2) / np.sum((pts.z - pts.z.mean()) ** 2), Cobertura95=dentro95))
cv_gp = pd.DataFrame(filas)
cv_kr = pd.read_csv(SALIDAS / "superficies_validacion.csv")
cv_todo = pd.concat([cv_kr, cv_gp], ignore_index=True).sort_values("RMSE").reset_index(drop=True)
cv_todo.to_csv(OUT / "gp_validacion_vs_kriging.csv", index=False)
print(cv_todo.round(3).to_string())

# ---------- 4. Superficie con el mejor GP, en la misma malla de 2 km ----------
mejor = cv_gp.sort_values("RMSE").Metodo.iloc[0]
kern_m, elev_m = KERNELS[mejor]
PASO = 2.0
ventana = zona.union_all()
x0, y0, x1, y1 = ventana.bounds
gx, gy = np.meshgrid(np.arange(x0 / 1000, x1 / 1000, PASO), np.arange(y0 / 1000, y1 / 1000, PASO))
dentro = shapely.contains_xy(ventana, gx.ravel() * 1000, gy.ravel() * 1000)
malla = pd.DataFrame({"x": gx.ravel()[dentro], "y": gy.ravel()[dentro]})
if elev_m:
    malla["elev"] = elevacion_en(malla[["x", "y"]].values * 1000)
    malla = malla.dropna().reset_index(drop=True)
t = time.time()
zp, sp = ajustes[mejor].predict(entradas(malla, elev_m), return_std=True)
print(f"Superficie {mejor}: {len(malla)} nodos en {time.time() - t:.0f} s")
sup = gpd.GeoDataFrame({"anomalia": zp, "desv": sp}, geometry=gpd.points_from_xy(malla.x * 1000, malla.y * 1000),
                       crs=zona.crs)
sup.to_file(OUT / "superficie_anomalia_gp.gpkg", driver="GPKG")

# Diferencia con la superficie de kriging del notebook 07 (mismos nodos si no hay elevación)
kr = gpd.read_file(SALIDAS / "superficie_anomalia_kriging.gpkg")
kx = np.round(kr.geometry.x.values / 1000, 3); ky = np.round(kr.geometry.y.values / 1000, 3)
idx = pd.Series(np.arange(len(kr)), index=pd.MultiIndex.from_arrays([kx, ky]))
clave = pd.MultiIndex.from_arrays([np.round(malla.x.values, 3), np.round(malla.y.values, 3)])
pos = idx.reindex(clave).values
sup["dif_kriging"] = np.where(np.isnan(pos), np.nan, zp - kr.anomalia.values[np.nan_to_num(pos).astype(int)])
print(f"GP − kriging: media {np.nanmean(sup.dif_kriging):.2f}, |dif| P95 {np.nanpercentile(np.abs(sup.dif_kriging), 95):.2f} pts %")

# ---------- 5. Figuras ----------
celdas = sup.geometry.buffer(PASO * 500, cap_style="square")
GRILLA = dict(color="0.3", lw=0.4, ls="--", alpha=0.5)
lim_d = np.nanpercentile(np.abs(sup.dif_kriging), 99)
fig, ax = plt.subplots(1, 3, figsize=(21, 8.5), layout="constrained")
for a, col, tit, kw, letra, etq in [
        (ax[0], "anomalia", f"Anomalía de lluvia ({mejor})", dict(cmap="RdBu", vmin=-25, vmax=25), "A", "Anomalía (%)"),
        (ax[1], "desv", "Incertidumbre del GP (desv. estándar)", dict(cmap="viridis"), "B", "Desv. estándar (pts %)"),
        (ax[2], "dif_kriging", "GP − kriging ordinario", dict(cmap="PuOr", vmin=-lim_d, vmax=lim_d), "C", "Diferencia (pts %)")]:
    mapa_base(a, zona, alpha=0.4)
    sup.set_geometry(celdas).plot(ax=a, column=col, lw=0, legend=True,
                                  legend_kwds={"shrink": 0.55, "label": etq}, **kw)
    zona.boundary.plot(ax=a, color="k", lw=0.8)
    if col == "desv":
        a.scatter(pts.x * 1000, pts.y * 1000, s=0.6, c="w", alpha=0.6, label="Centroides con dato")
    adornar(a, tit, letra)
fig.suptitle("Proceso gaussiano: la misma superficie que el kriging, con parámetros estimados por máxima verosimilitud",
             fontsize=14, fontweight="bold")
plt.savefig(FIG / "s07_gp_superficie.png", dpi=200, bbox_inches="tight")

orden = cv_todo.sort_values("RMSE", ascending=False)
col_m = ["#CC79A7" if m.startswith("GP") else "#0072B2" for m in orden.Metodo]
fig, ax = plt.subplots(figsize=(8, 4.5))
b = ax.barh(orden.Metodo, orden.RMSE, color=col_m, edgecolor="0.3", lw=0.5)
for bb, v in zip(b, orden.RMSE):
    ax.text(v + 0.01, bb.get_y() + bb.get_height() / 2, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlabel("RMSE en validación cruzada de 10 particiones (puntos de %)")
ax.set_title("Kriging frente a procesos gaussianos (misma validación)", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(0, orden.RMSE.max() * 1.15)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#0072B2", label="Interpoladores del notebook 07"),
                   Patch(color="#CC79A7", label="Procesos gaussianos")], loc="upper right", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "s08_gp_validacion.png", dpi=200, bbox_inches="tight")
print("Listo:", mejor)
