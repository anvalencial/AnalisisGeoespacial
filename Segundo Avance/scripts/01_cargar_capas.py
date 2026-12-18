"""Carga las capas base del Segundo Avance en Avance2.gdb.

Cada paso es la misma herramienta que se usaría desde ArcGIS Pro:
1. Project: inventario MenM_2025_2026 (polígonos, EPSG:9377) -> UTM 19N (EPSG:32619).
2. Feature To Point (Inside): un punto dentro de cada polígono, para el análisis de puntos.
3. Export Features: zona de estudio (ventana) y las 2444 cuencas seleccionadas.
Los originales no se modifican.
"""
import arcpy

GDB = r"D:\Maestria\Avance2\Avance2.gdb"
MENM = r"D:\Maestria\SedInConnect\Calibracion\Calibracion_IC.gdb\MenM_2025_2026_IC"
ZONA = r"D:\Maestria\Zona_Estudio_Organizada\zona_estudio_organizada.gpkg\main.area_estudio"
CUENCAS = r"D:\Maestria\SedInConnect\Calibracion\Calibrado\Cuencas_O3_Morfometria.gdb\Cuencas_O3_Conectadas_Torrenciales"
UTM19 = arcpy.SpatialReference(32619)
arcpy.env.overwriteOutput = True

# 1. Reproyectar. Se pide a ArcGIS la transformación de datum recomendada
#    (MAGNA-SIRGAS -> WGS 84) en lugar de dejarla implícita.
transf = arcpy.ListTransformations(arcpy.Describe(MENM).spatialReference, UTM19)
print("Transformaciones disponibles:", transf[:3])
poligonos = GDB + r"\Eventos\MenM_poligonos"
arcpy.management.Project(MENM, poligonos, UTM19, transf[0] if transf else "")

# 2. Un punto por polígono. INSIDE garantiza que el punto cae dentro del polígono
#    (el centroide puede quedar afuera en polígonos curvos).
puntos = GDB + r"\Eventos\MenM_puntos"
arcpy.management.FeatureToPoint(poligonos, puntos, "INSIDE")

# 3. Ventana y unidades de área
arcpy.conversion.ExportFeatures(ZONA, GDB + r"\Zona\zona_estudio")
arcpy.conversion.ExportFeatures(CUENCAS, GDB + r"\Zona\cuencas")

for capa in [MENM, poligonos, puntos, GDB + r"\Zona\zona_estudio", GDB + r"\Zona\cuencas"]:
    d = arcpy.Describe(capa)
    print(f"{d.name:40s} {arcpy.management.GetCount(capa)[0]:>7} elementos  {d.spatialReference.factoryCode}")
