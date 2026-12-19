# Compara la lluvia de las estaciones automáticas del IDEAM (limpiar_ideam.py) con CHIRPS v3 en el centroide
# más cercano, para ene-2025 a jun-2026. Figura: figuras\s06_ideam_chirps.png
import sys
sys.path.insert(0, r"D:\Maestria\Avance2\scripts\generadores")
from comun_nb import SETUP
exec(SETUP)                                   # mismas rutas, estilo y funciones de mapa que los notebooks
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from matplotlib.colors import LogNorm

c = pd.read_csv(r"D:\Maestria\Avance2\lluvia\CHIRPSv3_mensual_centroides_1981_2026.csv")
p = c[(c.fecha_mes >= "2025-01") & (c.fecha_mes <= "2026-06")]
ch = p.groupby(["ID_Salida", "Lon", "Lat"]).chirps_v3_mm_mes.sum().reset_index()
ch["anual"] = ch.chirps_v3_mm_mes / 1.5                     # 18 meses -> mm por año

e = gpd.read_file(r"D:\Maestria\Avance2\lluvia\ideam_estaciones.gpkg")
u = e[e.usar & e.en_zona].copy()
dist, i = cKDTree(ch[["Lon", "Lat"]].values).query(u[["longitud", "latitud"]].values)
u["chirps_anual"] = ch.anual.values[i]
u["razon"] = u.anual_equiv_mm / u.chirps_anual
rho, pv = spearmanr(u.anual_equiv_mm, u.chirps_anual)
dentro = ((u.razon > 1 / 1.5) & (u.razon < 1.5)).sum()
print(f"{len(u)} estaciones | Spearman {rho:.2f} (p = {pv:.3f}) | a menos de 1.5 veces de CHIRPS: {dentro}")
u.drop(columns="geometry").to_csv(SALIDAS / "ideam_vs_chirps.csv", index=False)

zona = gpd.read_file(GDB, layer="zona_estudio")
fig, ax = plt.subplots(1, 2, figsize=(16, 7.6), gridspec_kw={"width_ratios": [1, 1]})
a = ax[0]
lim = [250, 9000]
a.fill_between(lim, [l / 1.5 for l in lim], [l * 1.5 for l in lim], color="#1F6F66", alpha=0.12, label="± 1.5 veces")
a.plot(lim, lim, "k--", lw=1, label="1:1")
a.scatter(u.chirps_anual, u.anual_equiv_mm, s=55, color="#A8442A", edgecolors="w", zorder=3)
for _, r in u[(u.razon < 0.3) | (u.razon > 1.55)].iterrows():
    a.annotate(r.nombre.title(), (r.chirps_anual, r.anual_equiv_mm), xytext=(6, 4), textcoords="offset points", fontsize=9)
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(lim); a.set_ylim(lim)
marcas = [300, 500, 1000, 2000, 4000, 8000]
for eje in (a.xaxis, a.yaxis):
    eje.set_major_locator(plt.FixedLocator(marcas)); eje.set_minor_locator(plt.NullLocator())
    eje.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", " ")))
a.set_xlabel("CHIRPS v3 en el centroide más cercano (mm/año)"); a.set_ylabel("Estación IDEAM automática (mm/año)")
a.set_title(f"A. {len(u)} estaciones: Spearman {rho:.2f} (p = {pv:.2f})", loc="left", fontweight="bold")
a.legend(loc="upper left"); a.spines[["top", "right"]].set_visible(False)

b = ax[1]
mapa_base(b, zona, alpha=0.5)
zona.boundary.plot(ax=b, color="k", lw=0.8)
g = u.to_crs(zona.crs)
g.plot(ax=b, column="razon", cmap="RdBu", norm=LogNorm(1 / 3, 3), markersize=90, edgecolor="k", lw=0.5, legend=True,
       legend_kwds={"shrink": 0.6, "label": "IDEAM / CHIRPS", "ticks": [1 / 3, 0.5, 1, 2, 3]})
barra = fig.axes[-1]; barra.yaxis.set_minor_locator(plt.NullLocator())
barra.set_yticks([1 / 3, 0.5, 1, 2, 3], ["1/3", "1/2", "1", "2", "3"])
adornar(b, "Razón estación / CHIRPS", "B")
plt.tight_layout(); plt.savefig(FIG / "s06_ideam_chirps.png", dpi=200, bbox_inches="tight")
print("figura guardada")
