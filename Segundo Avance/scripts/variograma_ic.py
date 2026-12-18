# Variograma del índice de conectividad (IC): ¿a qué escala se organiza la conectividad?
# No es para interpolar (el IC ya se conoce en todas partes), sino para medir su estructura espacial
# y compararla con la escala del agrupamiento de los eventos (L no homogénea: hasta ~7 km).
#   1. Se agrega el IC calibrado de 12.5 m a celdas de 250 m (media).
#   2. Se toman 6 000 celdas al azar dentro de la zona y se calcula el variograma experimental con
#      intervalos finos (0.5 km) hasta 15 km y gruesos (5 km) hasta 150 km.
#   3. Se ajusta un modelo ANIDADO: pepita + esférico corto + esférico largo, porque el variograma
#      muestra dos escalas (un hombro a pocos km y una meseta regional cerca de 100 km).
#   4. Variogramas por dirección (0°, 45°, 90°, 135°, ±22.5°) para ver si hay anisotropía.
#   python variograma_ic.py   ->  figuras/s05_variograma_ic.png, salidas/variograma_ic*.csv
import sys, pathlib, time
sys.path.insert(0, str(pathlib.Path(__file__).parent / "generadores"))
from comun_nb import SETUP
exec(SETUP)

import warnings; warnings.filterwarnings("ignore")
import rasterio
from rasterio.transform import Affine
from rasterio.features import geometry_mask
from scipy.optimize import curve_fit

IC = r"D:\Maestria\SedInConnect\RedCompleta_ALOS12m\IC_RedCompleta_ALOS12m.tif"   # el mismo IC de los modelos
F = 20                  # 20 píxeles de 12.5 m = celda de 250 m
N = 6000                # celdas al azar para el variograma
SEMILLA = 42
BORDES = np.r_[np.arange(0, 15.01, 0.5), np.arange(20, 150.01, 5)] * 1000     # m
ESCALA_EVENTOS = 7      # km: agrupamiento de los eventos tras descontar la intensidad (L no homogénea)
t0 = time.time()

zona = gpd.read_file(GDB, layer="zona_estudio")
CACHE = SALIDAS / "ic_250m.tif"
if not CACHE.exists():
    with rasterio.open(IC) as r:
        nd = r.nodata; H, W = r.height // F, r.width // F
        agg = np.full((H, W), np.nan, dtype="float32")
        for i in range(H):                                  # franja a franja para no cargar 2.7 GB en memoria
            a = r.read(1, window=((i * F, (i + 1) * F), (0, W * F))).astype("float32")
            a[(a == nd) | ~np.isfinite(a) | (a < -50)] = np.nan
            b = a.reshape(F, W, F).transpose(1, 0, 2).reshape(W, F * F)
            ok = np.isfinite(b).sum(1) >= F * F / 2            # al menos la mitad de la celda con dato
            with np.errstate(all="ignore"):
                agg[i, ok] = np.nanmean(b[ok], axis=1)
        tr = r.transform * Affine.scale(F, F)
        perfil = r.profile | dict(height=H, width=W, transform=tr, nodata=np.nan, dtype="float32", compress="deflate", tiled=True)
    with rasterio.open(CACHE, "w", **perfil) as o:
        o.write(agg, 1)

with rasterio.open(CACHE) as r:
    agg = r.read(1); tr = r.transform; lim = r.bounds
dentro = ~geometry_mask(zona.geometry, out_shape=agg.shape, transform=tr)       # máscara rápida de la zona
agg[~dentro] = np.nan
filas, cols = np.where(np.isfinite(agg))
rng = np.random.default_rng(SEMILLA)
k = rng.choice(len(filas), N, replace=False)
x, y = rasterio.transform.xy(tr, filas[k], cols[k]); x, y = np.asarray(x), np.asarray(y)
z = agg[filas[k], cols[k]].astype(float)
VAR = z.var()
print(f"{len(filas):,} celdas de 250 m en la zona; {N} al azar. IC medio {z.mean():.2f}, varianza {VAR:.3f}")

# ---- Pares y variograma experimental ----
i, j = np.triu_indices(N, 1)
dx, dy = x[j] - x[i], y[j] - y[i]
h = np.hypot(dx, dy); g2 = 0.5 * (z[j] - z[i]) ** 2
az = (np.degrees(np.arctan2(dx, dy)) + 180) % 180                                # azimut 0–180 (0 = N–S)
del i, j, dx, dy

def experimental(sel=None):
    hh, gg = (h, g2) if sel is None else (h[sel], g2[sel])
    b = np.digitize(hh, BORDES) - 1
    ok = (b >= 0) & (b < len(BORDES) - 1)
    n = np.bincount(b[ok], minlength=len(BORDES) - 1)
    s = np.bincount(b[ok], weights=gg[ok], minlength=len(BORDES) - 1)
    d = np.bincount(b[ok], weights=hh[ok], minlength=len(BORDES) - 1)
    m = n > 30
    return d[m] / n[m], s[m] / n[m], n[m]

def esf(hh, a):
    r = np.minimum(hh / a, 1.0)
    return 1.5 * r - 0.5 * r ** 3

def anidado(hh, c0, c1, a1, c2, a2):
    return c0 + c1 * esf(hh, a1) + c2 * esf(hh, a2)

def ajustar(hh, gg, nn, c0=None):
    w = 1 / np.maximum(gg, 1e-6)                    # error relativo: cada intervalo pesa igual (con N(h) dominan los lejanos, que tienen millones de pares)
    if c0 is None:
        p0 = [0.15, 0.25, 5000, 0.5, 100000]
        lo, hi = [0, 0, 500, 0, 20000], [VAR, VAR, 15000, VAR * 1.5, 300000]
        p, _ = curve_fit(anidado, hh, gg, p0=p0, sigma=1 / w, bounds=(lo, hi), maxfev=20000)
        return p
    f = lambda hh, c1, a1, c2, a2: anidado(hh, c0, c1, a1, c2, a2)
    p, _ = curve_fit(f, hh, gg, p0=[0.25, 5000, 0.5, 100000], sigma=1 / w,
                     bounds=([0, 500, 0, 20000], [VAR, 15000, VAR * 1.5, 300000]), maxfev=20000)
    return np.r_[c0, p]

hb, gb, nb = experimental()
P = ajustar(hb, gb, nb)
c0, c1, a1, c2, a2 = P
tot = c0 + c1 + c2
rmse = np.sqrt(np.mean((anidado(hb, *P) - gb) ** 2))
print(f"Modelo anidado: pepita {c0:.3f} ({100 * c0 / tot:.0f} %), corto {c1:.3f} ({100 * c1 / tot:.0f} %) alcance {a1 / 1000:.1f} km, "
      f"largo {c2:.3f} ({100 * c2 / tot:.0f} %) alcance {a2 / 1000:.0f} km; meseta {tot:.3f} (varianza {VAR:.3f}); RMSE {rmse:.4f}")

# ---- Por dirección (misma pepita, se reajustan las dos estructuras) ----
DIRS = {0: "N–S (0°)", 45: "NE–SW (45°)", 90: "E–W (90°)", 135: "NW–SE (135°)"}
direc, filas_csv = {}, []
filas_csv.append(dict(tipo="omnidireccional", pepita=c0, c_corto=c1, alcance_corto_km=a1 / 1000,
                      c_largo=c2, alcance_largo_km=a2 / 1000, meseta=tot, rmse=rmse))
for a0 in DIRS:
    dif = np.abs(((az - a0) + 90) % 180 - 90)
    hd, gd, nd_ = experimental(dif <= 22.5)
    try:
        Pd = ajustar(hd, gd, nd_, c0=c0)
    except RuntimeError:
        Pd = np.full(5, np.nan)
    direc[a0] = (hd, gd, Pd)
    filas_csv.append(dict(tipo=f"direccion_{a0}", pepita=Pd[0], c_corto=Pd[1], alcance_corto_km=Pd[2] / 1000,
                          c_largo=Pd[3], alcance_largo_km=Pd[4] / 1000, meseta=np.nansum(Pd[[0, 1, 3]]),
                          rmse=np.sqrt(np.mean((anidado(hd, *Pd) - gd) ** 2))))
    print(f"  {DIRS[a0]:14s} corto {Pd[2] / 1000:5.1f} km  largo {Pd[4] / 1000:5.0f} km  meseta {np.nansum(Pd[[0, 1, 3]]):.3f}")
res = pd.DataFrame(filas_csv); res.to_csv(SALIDAS / "variograma_ic.csv", index=False)
pd.DataFrame(dict(distancia_km=hb / 1000, gamma=gb, pares=nb)).to_csv(SALIDAS / "variograma_ic_experimental.csv", index=False)
d_c = res.loc[res.tipo != "omnidireccional", "alcance_corto_km"]; d_l = res.loc[res.tipo != "omnidireccional", "alcance_largo_km"]
print(f"Razón de anisotropía: corto {d_c.max() / d_c.min():.2f}, largo {d_l.max() / d_l.min():.2f}")

# ---- Figura ----
COL_DIR = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(2, 2, wspace=0.22, hspace=0.3)
xx = np.linspace(1, 150000, 800)

ax = fig.add_subplot(gs[0, 0]); s = hb <= 20000
ax.axvspan(0, ESCALA_EVENTOS, color="#fdae61", alpha=0.2, lw=0, label=f"Agrupamiento de eventos (≤ {ESCALA_EVENTOS} km)")
ax.scatter(hb[s] / 1000, gb[s], s=np.clip(nb[s] / nb.max() * 120, 8, 60), color="#2b5d8a", zorder=4, label="Experimental (tamaño = n.º de pares)")
ax.plot(xx[xx <= 20000] / 1000, anidado(xx[xx <= 20000], *P), color="#d6604d", lw=2, label="Modelo anidado")
ax.plot(xx[xx <= 20000] / 1000, c0 + c1 * esf(xx[xx <= 20000], a1), color="#d6604d", lw=1, ls="--", label="Pepita + estructura corta")
ax.axhline(c0, color="0.5", lw=0.8, ls=":"); ax.text(19.6, c0, "pepita", ha="right", va="bottom", fontsize=8, color="0.4")
ax.axvline(a1 / 1000, color="#d6604d", lw=0.9, ls=":")
ax.text(a1 / 1000, ax.get_ylim()[0] if False else c0 * 0.55, f" alcance corto\n {a1 / 1000:.1f} km", fontsize=8.5, color="#b2182b")
ax.set(xlabel="Distancia (km)", ylabel="Semivarianza γ(h)", xlim=(0, 20), ylim=(0, None))
ax.set_title("A. Escala local (0–20 km)", loc="left"); ax.legend(fontsize=7.5, loc="center right")

ax = fig.add_subplot(gs[0, 1])
ax.scatter(hb / 1000, gb, s=10, color="#2b5d8a", zorder=4, label="Experimental")
ax.plot(xx / 1000, anidado(xx, *P), color="#d6604d", lw=2, label="Modelo anidado")
ax.axhline(VAR, color="0.5", lw=0.8, ls=":"); ax.text(2, VAR, "varianza total", va="bottom", fontsize=8, color="0.4")
for a_, t in [(a1, "corto"), (a2, "largo")]:
    ax.axvline(a_ / 1000, color="#d6604d", lw=0.9, ls=":")
    ax.text(a_ / 1000, 0.05, f" {t}: {a_ / 1000:.0f} km" if t == "largo" else f" {t}: {a_ / 1000:.1f} km", fontsize=8.5, color="#b2182b")
ax.set(xlabel="Distancia (km)", ylabel="Semivarianza γ(h)", xlim=(0, 150), ylim=(0, None))
ax.set_title("B. Escala regional (0–150 km)", loc="left"); ax.legend(fontsize=7.5, loc="lower right")

ax = fig.add_subplot(gs[1, 0])
for (a0, nom), c in zip(DIRS.items(), COL_DIR):
    hd, gd, Pd = direc[a0]
    ax.plot(hd / 1000, gd, "o", color=c, ms=3)
    if np.isfinite(Pd).all():
        ax.plot(xx / 1000, anidado(xx, *Pd), color=c, lw=1.4, label=f"{nom}: {Pd[2] / 1000:.1f} km / {Pd[4] / 1000:.0f} km")
ax.set(xlabel="Distancia (km)", ylabel="Semivarianza γ(h)", xlim=(0, 150), ylim=(0, None))
ax.set_title("C. Por dirección (±22.5°)", loc="left")
ax.legend(fontsize=7.5, loc="lower right", title="Dirección: alcance corto / largo", title_fontsize=7.5)

ax = fig.add_subplot(gs[1, 1])
mapa_base(ax, zona, rios=False)
im = ax.imshow(np.ma.masked_invalid(agg), extent=(lim.left, lim.right, lim.bottom, lim.top), cmap="RdYlBu_r",
               vmin=np.nanpercentile(agg, 2), vmax=np.nanpercentile(agg, 98), alpha=0.85, zorder=3)
zona.boundary.plot(ax=ax, color="0.15", lw=0.7, zorder=6)
ax.set_xlim(zona.total_bounds[[0, 2]]); ax.set_ylim(zona.total_bounds[[1, 3]])
cb = fig.colorbar(im, ax=ax, shrink=0.75, pad=0.02); cb.set_label("IC (media en celdas de 250 m)")
adornar(ax, "D. IC agregado a 250 m", crs=zona.crs, coords=False)
fig.savefig(FIG / "s05_variograma_ic.png", dpi=200, bbox_inches="tight", facecolor="white")
print(f"Listo en {time.time() - t0:.0f} s")

# ---- Versión ancha para la diapositiva (A, B y C en una fila) ----
fig, axs = plt.subplots(1, 3, figsize=(19, 5.6), gridspec_kw=dict(wspace=0.22))
ax = axs[0]; s = hb <= 20000; x20 = xx[xx <= 20000]
ax.axvspan(0, ESCALA_EVENTOS, color="#fdae61", alpha=0.25, lw=0, label=f"Eventos agrupados (≤ {ESCALA_EVENTOS} km)")
ax.scatter(hb[s] / 1000, gb[s], s=22, color="#2b5d8a", zorder=4, label="Experimental")
ax.plot(x20 / 1000, anidado(x20, *P), color="#d6604d", lw=2.2, label="Modelo anidado")
ax.axvline(a1 / 1000, color="#d6604d", lw=1, ls=":")
ax.text(a1 / 1000 + 0.3, 0.05, f"alcance corto {a1 / 1000:.1f} km", fontsize=11, color="#b2182b")
ax.set(xlabel="Distancia (km)", ylabel="Semivarianza γ(h)", xlim=(0, 20), ylim=(0, None))
ax.set_title("A. Escala local", loc="left"); ax.legend(fontsize=9.5, loc="center right")
ax = axs[1]
ax.scatter(hb / 1000, gb, s=14, color="#2b5d8a", zorder=4, label="Experimental")
ax.plot(xx / 1000, anidado(xx, *P), color="#d6604d", lw=2.2, label="Modelo anidado")
ax.axhline(VAR, color="0.5", lw=0.8, ls=":")
ax.axvline(a2 / 1000, color="#d6604d", lw=1, ls=":")
ax.text(a2 / 1000 - 2, 0.05, f"alcance regional {a2 / 1000:.0f} km", fontsize=11, color="#b2182b", ha="right")
ax.set(xlabel="Distancia (km)", xlim=(0, 150), ylim=(0, None))
ax.set_title("B. Escala regional", loc="left"); ax.legend(fontsize=9.5, loc="center right")
ax = axs[2]
for (a0, nom), c in zip(DIRS.items(), COL_DIR):
    hd, gd, Pd = direc[a0]
    ax.plot(hd / 1000, gd, "o", color=c, ms=3)
    if np.isfinite(Pd).all():
        ax.plot(xx / 1000, anidado(xx, *Pd), color=c, lw=1.6, label=f"{nom}: meseta {np.nansum(Pd[[0, 1, 3]]):.2f}, {Pd[4] / 1000:.0f} km")
ax.set(xlabel="Distancia (km)", xlim=(0, 150), ylim=(0, None))
ax.set_title("C. Por dirección", loc="left"); ax.legend(fontsize=9, loc="lower right")
fig.savefig(FIG / "s05b_variograma_ic_ancho.png", dpi=200, bbox_inches="tight", facecolor="white")
