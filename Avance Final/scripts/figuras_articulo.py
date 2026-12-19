# Figuras de síntesis del artículo final: qué variable se sostiene en cada modelo, cuál modelo limpia los
# residuos y cuál predice mejor, la familia lineal espacial completa y los coeficientes por región.
# Azul = positivo o sin autocorrelación; naranja = negativo o con autocorrelación (paleta segura para daltonismo).
#   python figuras_articulo.py   ->  figuras/4_articulo/*.png
import pathlib
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE = pathlib.Path(__file__).resolve().parents[1]
FIG = BASE / "figuras" / "4_articulo"; FIG.mkdir(parents=True, exist_ok=True)
AZUL, NARANJA, GRIS = "#0072B2", "#D55E00", "#AAAAAA"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

def titulo(ax, t): ax.set_title(t, loc="left", fontweight="bold", fontsize=10)
def num(x): return f"{x:.2f}".replace("-", "−")

def barras_moran(ax, filas):
    """filas: (modelo, I de Moran de los residuos, ¿p < 0.05?)"""
    filas = filas[::-1]
    ax.barh([f[0] for f in filas], [f[1] for f in filas], color=[NARANJA if f[2] else AZUL for f in filas])
    ax.axvline(0, color="k", lw=.8)
    for i, (_, v, sig) in enumerate(filas):
        ax.text(max(v, 0) + .007, i, num(v) + (" *" if sig else ""), va="center")
    ax.set_xlabel("I de Moran (* p < 0.05)")

# ---------------- 1. Qué modelo limpia los residuos y cuál predice mejor ----------------
# Moran: secuencia_pasos.csv y notebook 08 (BYM). R² fuera de muestra: validacion_areas.py y validacion_depurados.py
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.1))
barras_moran(ax[0], [("Tasa observada", .354, 1), ("Binomial negativa", .2352, 1), ("SAR", -.013, 0), ("SDM", -.012, 0), ("BYM", -.034, 1)])
ax[0].set_xlim(-.06, .42); titulo(ax[0], "A. ¿Queda autocorrelación en los residuos?")
r2 = [("Binomial negativa", .10, None), ("SAR", .13, .13), ("SDM", .15, .14), ("BYM", .24, .26)][::-1]
for i, (_, completo, depurado) in enumerate(r2):
    ax[1].barh(i + .2, completo, .36, color="white", edgecolor=AZUL, label="12 variables" if i == 0 else None)
    ax[1].text(completo + .004, i + .2, num(completo), va="center", fontsize=8)
    if depurado:
        ax[1].barh(i - .2, depurado, .36, color=AZUL, edgecolor=AZUL, label="Depurado" if i == 0 else None)
        ax[1].text(depurado + .004, i - .2, num(depurado), va="center", fontsize=8)
ax[1].set_yticks(range(len(r2)), [f[0] for f in r2]); ax[1].set_xlim(0, .31)
ax[1].legend(frameon=False, loc="lower right", bbox_to_anchor=(1, .3))
ax[1].set_xlabel("R² en cuencas que el modelo no vio"); titulo(ax[1], "B. ¿Cuál predice mejor?")
plt.tight_layout(); plt.savefig(FIG / "residuos_y_validacion.png", dpi=220); plt.close()

# ---------------- 2. Recorrido de cada variable por la secuencia ----------------
coef = pd.read_csv(BASE / "resultados" / "secuencia_coeficientes.csv")
bym = pd.read_csv(BASE / "resultados" / "bym_depurado.csv").query("modelo == 'BYM depurado + log Vf'")
D = {(r.modelo, r.variable): (r.coef, r.sig) for r in coef.itertuples()}
D[("1. Logística (puntos)", "Pendiente")] = (.389, True)      # salidas_modelos.py: solo entra en los puntos
for r in bym.itertuples():                                    # RR -> escala log; significativa si el intervalo no incluye 1
    D[("BYM", r.variable)] = (np.log(r.RR), r.IC95_inf > 1 or r.IC95_sup < 1)
filas = [("IC / % conectado", "Pct_conect"), ("Elevación", "Z_media_m"), ("log Vf", "log_Vf"), ("Lluvia media", "Lluvia_media_anual_mm"),
         ("Ígnea", "Geo_Ignea"), ("Metamórfica", "Geo_Metamorfica"), ("Pendiente", "Pendiente"), ("Densidad de drenaje", "Densidad_Drenaje_Dd"),
         ("Anomalía de lluvia", "Anomalia_lluvia_pct"), ("Distancia a falla", "Dist_falla_km"), ("Vías", "Dens_vias"),
         ("Integral hipsométrica", "Integral_Hipsometrica"), ("Curvatura en planta", "Curv_Plano_media")]
modelos = [("1. Logística (puntos)", "Logística\n(puntos)"), ("2. Binomial negativa", "Binomial\nnegativa"), ("3. SAR", "SAR"),
           ("4. SDM", "SDM\n(propia)"), ("4. SDM (vecinas)", "SDM\n(vecinas)"), ("BYM", "BYM")]
fig, ax = plt.subplots(figsize=(8.2, 5.4))
for i, (_, v) in enumerate(filas):
    ax.axhline(i, color="#EEEEEE", zorder=0)
    for j, (m, _) in enumerate(modelos):
        if (m, v) not in D:
            ax.text(j - .05, i, "–", va="center", ha="center", color="#BBBBBB"); continue
        b, sig = D[(m, v)]; color = AZUL if b > 0 else NARANJA
        ax.scatter(j - .2, i, s=60 + 520 * min(abs(b), .7) / .7, marker="o" if b > 0 else "s",
                   facecolor=color if sig else "white", edgecolor=color, lw=1.4, zorder=3)
        ax.text(j + .1, i, f"{b:+.2f}".replace("-", "−"), va="center", fontweight="bold" if sig else "normal", color="k" if sig else "#666666")
ax.set_yticks(range(len(filas)), [f[0] for f in filas]); ax.invert_yaxis()
ax.set_xticks(range(len(modelos)), [m[1] for m in modelos]); ax.xaxis.tick_top(); ax.tick_params(length=0); ax.set_xlim(-.55, 5.6)
for s in ax.spines.values(): s.set_visible(False)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=AZUL, ms=9, label="Positivo"), Line2D([], [], marker="s", ls="", color=NARANJA, ms=8, label="Negativo"),
                   Line2D([], [], marker="o", ls="", mfc="white", color="#555555", ms=9, label="Vacío: no significativo"),
                   Line2D([], [], marker="$–$", ls="", color="#999999", label="No entra al modelo")],
          ncol=4, loc="upper center", bbox_to_anchor=(.45, -.01), frameon=False)
plt.tight_layout(); plt.savefig(FIG / "recorrido_variables.png", dpi=220); plt.close()

# ---------------- 3. Familia lineal espacial con las 12 variables (notebook 05) ----------------
familia = [("OLS", 5648, .259, 1), ("SLX", 5580, .251, 1), ("SEM", 5283, -.014, 0), ("SAR", 5270, -.015, 0),
           ("SDEM", 5255, -.011, 0), ("SAC", 5251, -.001, 0), ("SDM", 5248, -.013, 0)]
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.2)); inv = familia[::-1]
ax[0].hlines(range(7), 5200, [f[1] for f in inv], color=GRIS, lw=1.2); ax[0].plot([f[1] for f in inv], range(7), "o", color=AZUL)
for i, f in enumerate(inv): ax[0].text(f[1] + 13, i, f"{f[1]:,}".replace(",", " "), va="center")
ax[0].set_yticks(range(7), [f[0] for f in inv]); ax[0].set_xlim(5200, 5730); ax[0].set_xlabel("AIC (menor es mejor)"); titulo(ax[0], "A. Ajuste")
barras_moran(ax[1], [(f[0], f[2], f[3]) for f in familia]); ax[1].set_xlim(-.05, .31); titulo(ax[1], "B. Autocorrelación que queda")
plt.tight_layout(); plt.savefig(FIG / "familia_espacial.png", dpi=220); plt.close()

# ---------------- 4. Regímenes: coeficientes por región (notebook 08) ----------------
variables = ["IC (% conectado)", "log Vf", "Elevación *", "Lluvia media *", "Dist. a falla *"]    # * cambia entre regiones (Chow)
b = [[.14, .18, .13, .06], [.01, .07, -.03, .11], [.14, .02, .29, .12], [.32, .03, .12, .22], [.14, .01, -.00, -.13]]
sig = [[1, 1, 1, 0], [0, 0, 0, 1], [1, 0, 1, 0], [1, 0, 1, 1], [1, 0, 0, 1]]
fig, ax = plt.subplots(figsize=(8.5, 3))
for j, (color, marca) in enumerate(zip(["#0072B2", "#E69F00", "#000000", "#CC79A7"], "osD^")):
    for i in range(len(variables)):
        ax.plot(b[i][j], i + (j - 1.5) * .17, marca, color=color, mfc=color if sig[i][j] else "white", ms=7)
    ax.plot([], [], marca, color=color, label=f"Región {j}")
ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(variables)), variables); ax.invert_yaxis()
ax.set_xlabel("Coeficiente (log tasa por DE; vacío: no significativo)"); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1, .5))
plt.tight_layout(); plt.savefig(FIG / "regimenes.png", dpi=220); plt.close()
print("Listo:", FIG)
