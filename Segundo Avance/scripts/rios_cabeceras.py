# Capa de referencia para los mapas: el río Medellín (Aburrá) y su continuación como Porce, trazados aguas abajo
# por la red de drenaje del DEM (from_node -> to_node) desde el centro de Medellín, y cabeceras municipales.
#   python rios_cabeceras.py  ->  referencia/rio_medellin_porce.gpkg y referencia/cabeceras.gpkg
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Point
from shapely.ops import linemerge
CRS = "EPSG:32619"
dr = gpd.read_file(r"D:\Maestria\ZonaEdier\Drenajes_Zona_Edier_O4.shp").to_crs(CRS)
# Coordenadas aproximadas (WGS84) del parque principal de cada cabecera; verificar con el MGN del DANE si se publica
cab = pd.DataFrame([
    ("Medellín", 6.2476, -75.5658), ("Santa Rosa de Osos", 6.6466, -75.4618), ("Yarumal", 6.9635, -75.4171),
    ("Anorí", 7.0743, -75.1480), ("Zaragoza", 7.4896, -74.8693), ("El Bagre", 7.5976, -74.8025), ("Nechí", 8.0943, -74.7757),
    ("Rionegro", 6.1551, -75.3737), ("Sonsón", 5.7118, -75.3106), ("Abejorral", 5.7893, -75.4282),
    ("Aguadas", 5.6094, -75.4561), ("Salamina", 5.4033, -75.4869), ("Manizales", 5.0689, -75.5174),
    ("Marinilla", 6.1738, -75.3363), ("La Ceja", 6.0306, -75.4318), ("Pácora", 5.5272, -75.4597)],
    columns=["Nombre", "lat", "lon"])
cab = gpd.GeoDataFrame(cab, geometry=gpd.points_from_xy(cab.lon, cab.lat), crs="EPSG:4326").to_crs(CRS)
zona = gpd.read_file(r"D:\Maestria\Avance2\Avance2.gdb", layer="zona_estudio").to_crs(CRS)
cab["Dentro_zona"] = cab.within(zona.union_all())
cab.to_file(r"D:\Maestria\Avance2\referencia\cabeceras.gpkg", driver="GPKG")
print(cab[["Nombre", "lat", "Dentro_zona"]].to_string())
# Arranque: el tramo de mayor orden (grid_code) a menos de 3 km del centro de Medellín
p0 = cab.geometry.iloc[0]
cerca = dr[dr.distance(p0) < 3000]
print("tramos cerca de Medellín:", len(cerca), "orden máx:", cerca.grid_code.max() if len(cerca) else None)
ini = cerca.sort_values("grid_code").iloc[-1]
sig = dict(zip(dr.from_node, dr.index))
camino, nodo = [], ini.from_node
while nodo in sig and len(camino) < 20000:
    i = sig[nodo]; camino.append(i); nodo = dr.at[i, "to_node"]
rio = dr.loc[camino].copy()
rio["dist_km"] = rio.length.cumsum() / 1000
lat = gpd.GeoSeries(rio.geometry.centroid, crs=CRS).to_crs(4326).y.values
# Nombres por tramo: Medellín (Aburrá) hasta la confluencia con el río Grande (~6.55° N), luego Porce
rio["Nombre"] = np.where(lat < 6.55, "Río Medellín (Aburrá)", "Río Porce")
out = rio.dissolve("Nombre", as_index=False)[["Nombre", "geometry"]]
out["geometry"] = out.geometry.apply(lambda g: linemerge(g) if g.geom_type == "MultiLineString" else g)
out.to_file(r"D:\Maestria\Avance2\referencia\rio_medellin_porce.gpkg", driver="GPKG")
fin = gpd.GeoSeries([rio.geometry.iloc[-1].centroid], crs=CRS).to_crs(4326).iloc[0]
print(f"trazado: {len(rio)} tramos, {rio.dist_km.iloc[-1]:.0f} km; termina en {fin.y:.3f} N, {fin.x:.3f} W")
print(out.assign(km=out.length / 1000)[["Nombre", "km"]])
