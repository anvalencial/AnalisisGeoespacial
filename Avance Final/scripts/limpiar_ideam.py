# Limpia la lluvia diaria IDEAM (descargar_ideam.py) y resume cada estación para el periodo ene-2025 a jun-2026.
# Salidas en D:\Maestria\Avance2\lluvia:
#   ideam_diaria_limpia.csv       -> días válidos
#   ideam_estaciones.gpkg / .csv  -> una fila por estación: cobertura, lluvia total, Rx1day, Rx3day, dentro de la zona
import os, sys
env = os.path.dirname(sys.executable)
os.environ["PATH"] = os.pathsep.join([env, os.path.join(env, "Library", "bin")] + [p for p in os.environ["PATH"].split(os.pathsep) if "taudem" not in p.lower()])
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"] = os.path.join(env, "Library", "share", "proj")
import pandas as pd, numpy as np, geopandas as gpd

CARPETA = r"D:\Maestria\Avance2\lluvia"
DIAS_PERIODO = 546           # 1-ene-2025 a 30-jun-2026
MIN_REGISTROS = 120          # de 144 posibles (registro cada 10 min): día casi completo
MAX_DIARIA = 300             # mm: por encima se considera error de sensor
COBERTURA = 0.8              # fracción mínima de días válidos para usar la estación

d = pd.read_csv(os.path.join(CARPETA, "ideam_diaria_2025_2026.csv"), dtype={"codigoestacion": str}, parse_dates=["dia"])
n0 = len(d)
media_registro = d.lluvia_mm / d.n_registros
d["atascado"] = (d.max_registro > 0.5) & (np.abs(media_registro - d.max_registro) < 1e-6)   # mismo valor en todos los registros
d["incompleto"] = d.n_registros < MIN_REGISTROS
d["excesivo"] = d.lluvia_mm > MAX_DIARIA
d["valido"] = ~(d.atascado | d.incompleto | d.excesivo)
print(f"Días: {n0} | atascados {d.atascado.sum()} | incompletos {d.incompleto.sum()} | > {MAX_DIARIA} mm {d.excesivo.sum()} | válidos {d.valido.sum()}")
v = d[d.valido].copy()

# Coordenadas: algunas estaciones traen dos versiones; se usa la más frecuente
coord = d.groupby(["codigoestacion", "latitud", "longitud"]).size().reset_index(name="n").sort_values("n").groupby("codigoestacion").tail(1)

def resumen(g):
    s = g.set_index("dia").lluvia_mm.asfreq("D")             # serie diaria con huecos como NaN
    return pd.Series({"nombre": g.nombreestacion.iloc[0], "dias_validos": s.notna().sum(),
                      "media_diaria_mm": s.mean(), "Rx1day_mm": s.max(), "Rx3day_mm": s.rolling(3).sum().max(),
                      "dias_mayor_50mm": (s > 50).sum()})
est = v.groupby("codigoestacion").apply(resumen).reset_index().merge(coord[["codigoestacion", "latitud", "longitud"]])
est["cobertura"] = est.dias_validos / DIAS_PERIODO
est["lluvia_periodo_mm"] = est.media_diaria_mm * DIAS_PERIODO       # total del periodo corrigiendo por días faltantes
est["anual_equiv_mm"] = est.media_diaria_mm * 365
est["solo_ceros"] = est.anual_equiv_mm < 300
zona = gpd.read_file(r"D:\Maestria\Avance2\Avance2.gdb", layer="zona_estudio")
g = gpd.GeoDataFrame(est, geometry=gpd.points_from_xy(est.longitud, est.latitud), crs=4326).to_crs(zona.crs)
g["en_zona"] = g.within(zona.union_all())
g["usar"] = (g.cobertura >= COBERTURA) & ~g.solo_ceros
print(f"Estaciones: {len(g)} | solo ceros {g.solo_ceros.sum()} | cobertura >= {COBERTURA:.0%}: {(g.cobertura >= COBERTURA).sum()}"
      f" | usables {g.usar.sum()} (dentro de la zona {(g.usar & g.en_zona).sum()})")
print(g[g.usar][["anual_equiv_mm", "Rx1day_mm", "Rx3day_mm", "dias_mayor_50mm"]].describe().round(0).to_string())

v[["codigoestacion", "nombreestacion", "latitud", "longitud", "dia", "lluvia_mm"]].to_csv(os.path.join(CARPETA, "ideam_diaria_limpia.csv"), index=False)
g.to_file(os.path.join(CARPETA, "ideam_estaciones.gpkg"), driver="GPKG")
g.drop(columns="geometry").to_csv(os.path.join(CARPETA, "ideam_estaciones.csv"), index=False)
