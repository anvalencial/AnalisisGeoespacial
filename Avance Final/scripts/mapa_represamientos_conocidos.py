# Mapa 32: cuencas prioritarias del BYM (fuera de muestra) con los represamientos conocidos encima.
# Pregunta: ¿las cuencas donde se concentran los eventos coinciden con los represamientos?
#   python mapa_represamientos_conocidos.py  ->  figuras/mapas_individuales/2_areas/32_prioritarias_y_represamientos.png
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)

import warnings; warnings.filterwarnings("ignore")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

OUT = FIG / "mapas_individuales" / "2_areas"
zona = gpd.read_file(GDB, layer="zona_estudio"); CRS = zona.crs
cu = gpd.read_file(SALIDAS / "cuencas_tabla.gpkg").to_crs(CRS)
cu["log_Vf"] = np.log(cu["Vf_mediana"])
VARS = ["Pct_conect", "log_Vf", "Z_media_m", "Integral_Hipsometrica", "Densidad_Drenaje_Dd", "Curv_Plano_media",
        "Lluvia_media_anual_mm", "Anomalia_lluvia_pct", "Dist_falla_km", "Dens_vias", "Geo_Ignea", "Geo_Metamorfica"]
datos = cu.dropna(subset=VARS).reset_index(drop=True); print("cuencas", len(datos))

# tasa predicha por el BYM en validación cruzada (cada cuenca predicha sin verla)
b = pd.read_csv(SALIDAS / "validacion" / "pred_bym.csv.acum")
datos["mu_bym_cv"] = np.nan; datos.loc[b.id.values - 1, "mu_bym_cv"] = b.mu_BYM.values
datos["tasa_bym_cv"] = datos["mu_bym_cv"] / datos["Area_km2"]
corte = datos["tasa_bym_cv"].quantile(0.8)
top = datos.tasa_bym_cv >= corte

# represamientos conocidos (inventario de la tesis + Geohazard)
rep = gpd.read_file(r"D:\Maestria\Zona_Estudio_Organizada\zona_estudio_organizada.gpkg", layer="represamientos").to_crs(CRS)
rep = rep[rep["En_area_estudio"] == 1].copy()
j = gpd.sjoin(rep[["Name", "geometry"]], datos[["ID_Salida", "n_mm", "tasa_bym_cv", "geometry"]], predicate="within", how="left")
datos["pct_bym"] = datos.tasa_bym_cv.rank(pct=True)
j = j.merge(datos[["ID_Salida", "pct_bym"]], on="ID_Salida", how="left")
dentro = j["ID_Salida"].notna()
print(j[["Name", "ID_Salida", "n_mm", "pct_bym"]].to_string())
print("Dentro de las cuencas modeladas:", dentro.sum(), "| en el 20 % prioritario:", (j.pct_bym >= 0.8).sum(),
      "| percentil mediano:", round(j.pct_bym.median(), 2))

fig, ax = plt.subplots(figsize=(7.2, 8.6))
mapa_base(ax, zona)
zona.boundary.plot(ax=ax, color="0.15", lw=0.8, zorder=6)
datos.plot(ax=ax, color="#fee8c8", ec="0.5", lw=0.06, alpha=0.9, zorder=3)
datos[top].plot(ax=ax, color="#b30000", ec="0.3", lw=0.08, zorder=4)
rd = rep[rep.Name.isin(j.loc[dentro, "Name"])]
rf = rep[~rep.Name.isin(j.loc[dentro, "Name"])]
rf.plot(ax=ax, marker="^", color="white", ec="black", lw=0.8, markersize=38, zorder=8)
rd.plot(ax=ax, marker="^", color="#0072B2", ec="black", lw=0.8, markersize=48, zorder=9)
for _, r in rep.iterrows():
    ax.annotate(r.Name, (r.geometry.x, r.geometry.y), xytext=(4, 3), textcoords="offset points", fontsize=6,
                zorder=10, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
lg = ax.legend(handles=[
    Patch(fc="#b30000", label=f"20 % prioritario BYM ({top.sum()} cuencas)"),
    Patch(fc="#fee8c8", ec="0.5", label="Resto de cuencas modeladas"),
    Line2D([], [], marker="^", ls="", mfc="#0072B2", mec="black", ms=7, label=f"Represamiento dentro de una cuenca modelada ({len(rd)})"),
    Line2D([], [], marker="^", ls="", mfc="white", mec="black", ms=7, label=f"Represamiento fuera de las cuencas ({len(rf)})")],
    title="Prioridad y represamientos conocidos", loc="lower left", fontsize=6.3, title_fontsize=7, frameon=True)
lg.set_zorder(20)
adornar(ax, "Cuencas prioritarias del BYM y represamientos conocidos", crs=CRS, coords=True)
fig.text(0.02, 0.006, "Fuente: inventario fotointerpretado 2025–2026; inventario de represamientos de la tesis y Geohazard "
         "(coordenadas G aproximadas); DEM ALOS 12.5 m", fontsize=5.8, color="0.35", ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.015, 1, 1))
fig.savefig(OUT / "32_prioritarias_y_represamientos.png", dpi=220, bbox_inches="tight", facecolor="white")
print("ok 32_prioritarias_y_represamientos")
