# Mapa 33: cuencas con potencial de represamiento (valle estrecho + eventos que llegan al cauce) y represamientos conocidos,
# y prueba de permutación: ¿los represamientos están más cerca de las candidatas que puntos al azar en la zona?
import sys, pathlib, json
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)
import warnings; warnings.filterwarnings("ignore")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
O = SALIDAS / "final"
zona = gpd.read_file(GDB, layer="zona_estudio"); CRS = zona.crs
cp = gpd.read_file(O / "cuencas_potencial.gpkg").to_crs(CRS)
rep = gpd.read_file(r"D:\Maestria\Zona_Estudio_Organizada\zona_estudio_organizada.gpkg", layer="represamientos").to_crs(CRS)
rep = rep[rep.En_area_estudio == 1]
cand = cp[cp.candidata.astype(bool)]; u = cand.union_all()
d_rep = rep.distance(u) / 1000
rng = np.random.default_rng(42)
pts = zona.sample_points(40000, rng=rng).explode(index_parts=False)
d_pts = (pts.distance(u) / 1000).values
med = np.array([np.median(rng.choice(d_pts, len(rep), replace=False)) for _ in range(5000)])
p = float((med <= np.median(d_rep)).mean())
print(f"Represamientos: mediana {np.median(d_rep):.1f} km; azar en la zona: mediana {np.median(med):.1f} km; p = {p:.3f}")
r = json.load(open(O / "resumen_potencial.json")); r.update({"perm_med_rep": float(np.median(d_rep)), "perm_med_azar": float(np.median(med)), "perm_p": p})
json.dump(r, open(O / "resumen_potencial.json", "w"), indent=1)

fig, ax = plt.subplots(figsize=(7.2, 8.6))
mapa_base(ax, zona); zona.boundary.plot(ax=ax, color="0.15", lw=0.8, zorder=6)
cp.plot(ax=ax, color="#f0f0f0", ec="0.6", lw=0.05, alpha=0.9, zorder=3)
cp[cp.valle_estrecho.astype(bool)].plot(ax=ax, color="#9ecae1", ec="0.5", lw=0.06, zorder=4)
cand.plot(ax=ax, color="#08519c", ec="0.2", lw=0.08, zorder=5)
rep.plot(ax=ax, marker="^", color="#E69F00", ec="black", lw=0.8, markersize=48, zorder=9)
for _, rr in rep.iterrows():
    ax.annotate(rr.Name, (rr.geometry.x, rr.geometry.y), xytext=(4, 3), textcoords="offset points", fontsize=6, zorder=10,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75))
lg = ax.legend(handles=[Patch(fc="#08519c", label=f"Valle estrecho con eventos que llegan al cauce ({len(cand)})"),
                        Patch(fc="#9ecae1", ec="0.5", label=f"Valle estrecho sin eventos que lleguen ({int(cp.valle_estrecho.astype(bool).sum()) - len(cand)})"),
                        Patch(fc="#f0f0f0", ec="0.6", label="Resto de cuencas"),
                        Line2D([], [], marker="^", ls="", mfc="#E69F00", mec="black", ms=7, label=f"Represamiento conocido ({len(rep)})")],
               title="Potencial de represamiento", loc="lower left", fontsize=6.3, title_fontsize=7, frameon=True)
lg.set_zorder(20)
adornar(ax, "Cuencas con potencial de represamiento", crs=CRS, coords=True)
fig.text(0.02, 0.006, "Valle estrecho: tercil inferior de Vf. Eventos que llegan: revisión manual + modelo logístico. "
         "Fuente: inventario 2025–2026; DEM ALOS 12.5 m", fontsize=5.8, color="0.35", ha="left", va="bottom")
fig.tight_layout(rect=(0, 0.015, 1, 1))
fig.savefig(FIG / "mapas_individuales" / "2_areas" / "33_potencial_represamiento.png", dpi=220, bbox_inches="tight", facecolor="white")
print("ok 33")
