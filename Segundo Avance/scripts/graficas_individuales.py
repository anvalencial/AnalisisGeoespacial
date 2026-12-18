# Gráficas individuales: vuelve a ejecutar los notebooks del segundo avance en una COPIA aparte
# (no toca salidas/ ni figuras/) y, cada vez que un notebook guarda una figura, guarda además cada
# gráfica (cada eje que no es un mapa) como archivo propio en PNG y en SVG editable.
#   python graficas_individuales.py [01 02 ...]   ->  figuras/graficas_individuales/<parte>/<figura>_<letra>.png/.svg
# El SVG conserva el texto como texto: se puede abrir y modificar en Inkscape, Illustrator o PowerPoint.
import sys, json, shutil, subprocess, pathlib, time

BASE = pathlib.Path(r"D:\Maestria\Avance2")
TMP = pathlib.Path(r"D:\Maestria\tmp\graficas_run")
GRAF = BASE / "figuras" / "graficas_individuales"
NOTEBOOKS = {"01": "01_puntos_parte1", "02": "02_puntos_parte2", "03": "03_puntos_parte3",
             "06": "06_puntos_binomial", "05": "05_areas", "08": "08_car_gwr", "07": "07_superficies",
             "04": "04_tabla_cuencas"}                        # 04 al final: recalcula la tabla y es el más lento
PARTE = {"01": "1_puntos", "02": "1_puntos", "03": "1_puntos", "06": "1_puntos",
         "04": "2_areas", "05": "2_areas", "08": "2_areas", "07": "3_superficies"}

GANCHO = r'''
# --- Celda agregada por graficas_individuales.py: copia aparte y una gráfica por archivo ---
import pathlib as _pl, shutil as _sh, subprocess as _sp, matplotlib as _mpl, matplotlib.figure as _mf
_mpl.rcParams["svg.fonttype"] = "none"                      # texto editable en el SVG
_FIG_REAL = _pl.Path(r"D:\Maestria\Avance2\figuras")
FIG = _pl.Path(r"__TMP__") / "figuras"; FIG.mkdir(parents=True, exist_ok=True)
SALIDAS = _pl.Path(r"__TMP__") / "salidas"
_GRAF = _pl.Path(r"__GRAF__"); _GRAF.mkdir(parents=True, exist_ok=True)
_orig_savefig = _mf.Figure.savefig
def _savefig(self, fname, *a, **k):
    p = _pl.Path(str(fname))
    if p.parent.resolve() == _FIG_REAL.resolve():           # nunca escribir en la carpeta real de figuras
        p = FIG / p.name
    r = _orig_savefig(self, p, *a, **k)
    try:
        self.canvas.draw(); rend = self.canvas.get_renderer()
        ejes = [ax for ax in self.axes if ax.get_visible() and ax.axison and ax.get_label() != "<colorbar>"
                and ax.get_aspect() == "auto" and (ax.lines or ax.collections or ax.patches or ax.images or ax.containers)]
        for i, ax in enumerate(ejes):
            bb = ax.get_tightbbox(rend).transformed(self.dpi_scale_trans.inverted()).padded(0.06)
            for ext in ("png", "svg"):
                _orig_savefig(self, _GRAF / f"{p.stem}_{chr(97 + i)}.{ext}", dpi=220, bbox_inches=bb, facecolor="white")
        if ejes: print(f"[gráficas] {p.stem}: {len(ejes)}")
    except Exception as e:
        print("[gráficas] error en", p.stem, e)
    return r
_mf.Figure.savefig = _savefig
# R (CARBayes/INLA) ya se corrió: en la copia se reutilizan sus resultados en lugar de repetir horas de MCMC
_run_real = _sp.run
def _run(args, *a, **k):
    if args and "Rscript" in str(args[0]):
        print("[gráficas] se reutilizan los resultados de R ya guardados")
        return _sp.CompletedProcess(args, 0, stdout="", stderr="")
    return _run_real(args, *a, **k)
_sp.run = _run
'''

def preparar():
    if not (TMP / "salidas").exists():
        shutil.copytree(BASE / "salidas", TMP / "salidas")
    (TMP / "nb").mkdir(parents=True, exist_ok=True)

def correr(clave):
    nombre = NOTEBOOKS[clave]
    nb = json.loads((BASE / f"{nombre}.ipynb").read_text(encoding="utf-8"))
    destino = GRAF / PARTE[clave]
    celda = {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
             "source": GANCHO.replace("__TMP__", str(TMP)).replace("__GRAF__", str(destino))}
    i = next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "SETUP" in "".join(c["source"])
             ) if any(c["cell_type"] == "code" and "SETUP" in "".join(c["source"]) for c in nb["cells"]) else \
        next(k for k, c in enumerate(nb["cells"]) if c["cell_type"] == "code")
    nb["cells"].insert(i + 1, celda)
    ruta = TMP / "nb" / f"{nombre}.ipynb"
    ruta.write_text(json.dumps(nb, ensure_ascii=False), encoding="utf-8")
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                        "--ExecutePreprocessor.timeout=7200", str(ruta)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", cwd=str(BASE))
    print(f"{nombre}: código {r.returncode} en {(time.time() - t) / 60:.1f} min", flush=True)
    if r.returncode:
        print(r.stderr[-2500:], flush=True)
    salida = json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else {"cells": []}
    for c in salida["cells"]:
        for o in c.get("outputs", []):
            txt = "".join(o.get("text", ""))
            for linea in txt.splitlines():
                if linea.startswith("[gráficas]"):
                    print("   ", linea, flush=True)

if __name__ == "__main__":
    preparar()
    for clave in (sys.argv[1:] or list(NOTEBOOKS)):
        correr(clave)
    print("Listo:", GRAF)
