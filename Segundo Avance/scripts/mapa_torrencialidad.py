# Mapas de torrencialidad de las cuencas de orden 3 y de las 2 444 cuencas seleccionadas (conectadas y torrenciales).
# Torrencialidad según Wilford et al. (2004), con el índice de Melton y la longitud de la cuenca (campo A_Wil060):
#   baja = creciente (Melton < 0.3), media = inundación de detritos, alta = flujo de detritos.
# Selección de la tesis: torrencialidad media o alta (Melton >= 0.3) y conectividad alta o muy alta.
#   python mapa_torrencialidad.py  ->  figuras/mapas_individuales/0_base/30_*.png y 31_*.png
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)
import warnings; warnings.filterwarnings("ignore")
from matplotlib.patches import Patch

OUT = FIG / "mapas_individuales" / "0_base"; OUT.mkdir(parents=True, exist_ok=True)
GDBC = r"D:\Maestria\SedInConnect\Calibracion\Calibrado\Cuencas_O3_Morfometria.gdb"
zona = gpd.read_file(GDB, layer="zona_estudio"); CRS = zona.crs
todas = gpd.read_file(GDBC, layer="Cuencas_O3_Morfometria").to_crs(CRS)
sel = gpd.read_file(GDBC, layer="Cuencas_O3_Conectadas_Torrenciales").to_crs(CRS)
todas = todas[todas.representative_point().within(zona.union_all())]
sel = sel[sel.representative_point().within(zona.union_all())]
FUENTE = "Fuente: DEM ALOS 12.5 m; índice de Melton y clases de Wilford et al. (2004); índice de conectividad calibrado (SedInConnect)"

def lienzo():
    fig, ax = plt.subplots(figsize=(7.2, 8.6))
    mapa_base(ax, zona)
    zona.boundary.plot(ax=ax, color="0.15", lw=0.8, zorder=6)
    return fig, ax

def cerrar(fig, ax, nombre, titulo):
    adornar(ax, titulo, crs=CRS, coords=True)
    fig.text(0.02, 0.006, FUENTE, fontsize=5.6, color="0.35", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.015, 1, 1))
    fig.savefig(OUT / f"{nombre}.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig); print("ok", nombre)

def clase(s):
    s = s.astype(str).str.lower()
    return np.where(s.str.contains("flujo"), "alta", np.where(s.str.contains("inundaci"), "media", "baja"))

# ---- A. Todas las cuencas de orden 3 por torrencialidad, con las seleccionadas resaltadas ----
todas["torr"] = clase(todas["A_Wil060"])
TORR = {"baja": ("#fee8a0", "Baja · creciente (Melton < 0.3)"),
        "media": ("#f08c3a", "Media · inundación de detritos"),
        "alta": ("#a50f15", "Alta · flujo de detritos")}
fig, ax = lienzo()
for k, (c, _) in TORR.items():
    todas[todas.torr == k].plot(ax=ax, color=c, ec="0.45", lw=0.05, alpha=0.9, zorder=3)
sel.boundary.plot(ax=ax, color="#08306b", lw=0.35, zorder=5)
n_sel = sel.assign(torr=clase(sel["A_Wil060"])).torr.value_counts()
el = [Patch(fc=c, ec="0.4", lw=0.4, label=f"{n}  ({(todas.torr == k).sum():,})".replace(",", " ")) for k, (c, n) in TORR.items()]
el.append(Patch(fc="none", ec="#08306b", lw=1.1, label=f"Seleccionadas: conectadas y torrenciales ({len(sel):,})".replace(",", " ")))
lg = ax.legend(handles=el, title=f"Torrencialidad · {len(todas):,} cuencas de orden 3".replace(",", " "),
               loc="lower left", fontsize=6.3, title_fontsize=6.8, frameon=True); lg.set_zorder(20)
cerrar(fig, ax, "30_torrencialidad_cuencas", "Torrencialidad de las cuencas de orden 3")

# ---- B. Solo las seleccionadas: torrencialidad × conectividad ----
sel["torr"] = clase(sel["A_Wil060"])
sel["con"] = np.where(sel["Conectiv"].astype(str).str.contains("Muy alta"), "muy alta", "alta")
COMB = {("media", "alta"): ("#fdbe85", "Torrencialidad media · conectividad alta"),
        ("media", "muy alta"): ("#e6550d", "Torrencialidad media · conectividad muy alta"),
        ("alta", "alta"): ("#9e9ac8", "Torrencialidad alta · conectividad alta"),
        ("alta", "muy alta"): ("#54278f", "Torrencialidad alta · conectividad muy alta")}
fig, ax = lienzo()
el = []
for (t, c_), (col, nom) in COMB.items():
    s = sel[(sel.torr == t) & (sel.con == c_)]
    s.plot(ax=ax, color=col, ec="0.3", lw=0.08, alpha=0.95, zorder=4 if t == "alta" else 3)
    el.append(Patch(fc=col, ec="0.4", lw=0.4, label=f"{nom}  ({len(s)})"))
lg = ax.legend(handles=el, title=f"Cuencas seleccionadas ({len(sel):,})".replace(",", " "),
               loc="lower left", fontsize=6.3, title_fontsize=6.8, frameon=True); lg.set_zorder(20)
cerrar(fig, ax, "31_seleccionadas_torrencialidad_conectividad", "Cuencas seleccionadas: torrencialidad y conectividad")
print(todas.torr.value_counts().to_dict(), pd.crosstab(sel.torr, sel.con).to_dict())
