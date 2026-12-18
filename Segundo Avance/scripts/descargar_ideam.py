# Descarga la lluvia de las estaciones automáticas del IDEAM (datos.gov.co, conjunto s54a-sgyg),
# sumada por día en el servidor, para el rectángulo de la zona de estudio, ene-2025 a jun-2026.
# Uso: python descargar_ideam.py
import json, time, urllib.parse, urllib.request
from datetime import date, timedelta
import pandas as pd

URL = "https://www.datos.gov.co/resource/s54a-sgyg.json"
CAJA = "latitud::number between 4.89 and 8.203 and longitud::number between -76.971 and -74.346"
SALIDA = r"D:\Maestria\Avance2\lluvia\ideam_diaria_2025_2026.csv"
INICIO, FIN, PASO = date(2025, 1, 1), date(2026, 7, 1), 15   # ventanas de 15 días para no pasar el tiempo límite

def pedir(a, b, intentos=4):
    q = {"$select": "codigoestacion, nombreestacion, latitud, longitud, date_trunc_ymd(fechaobservacion) as dia, "
                    "sum(valorobservado::number) as lluvia_mm, count(*) as n_registros, max(valorobservado::number) as max_registro",
         "$where": f"{CAJA} and fechaobservacion >= '{a}T00:00:00' and fechaobservacion < '{b}T00:00:00'",
         "$group": "codigoestacion, nombreestacion, latitud, longitud, dia",
         "$limit": "50000"}
    url = URL + "?" + urllib.parse.urlencode(q)
    for k in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=300) as r:
                return json.load(r)
        except Exception as e:
            print(f"   reintento {k + 1} ({e})", flush=True); time.sleep(10)
    raise RuntimeError(f"No se pudo descargar {a} a {b}")

partes = []
a = INICIO
while a < FIN:
    b = min(a + timedelta(days=PASO), FIN)
    t = time.time(); filas = pedir(a, b)
    print(f"{a} a {b}: {len(filas)} filas ({time.time() - t:.0f} s)", flush=True)
    partes.append(pd.DataFrame(filas)); a = b

df = pd.concat(partes, ignore_index=True)
for c in ["latitud", "longitud", "lluvia_mm", "n_registros", "max_registro"]:
    df[c] = pd.to_numeric(df[c])
df["dia"] = pd.to_datetime(df["dia"]).dt.date
df.sort_values(["codigoestacion", "dia"]).to_csv(SALIDA, index=False)
print(f"Listo: {len(df)} filas, {df.codigoestacion.nunique()} estaciones -> {SALIDA}")
