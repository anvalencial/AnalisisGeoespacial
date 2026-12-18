# -*- coding: utf-8 -*-
# Paso 2 del proyecto de ArcMap (correr con el Python de ArcMap 10.8, C:\Python27\ArcGIS10.8\python.exe):
# arma el proyecto Mapas_segundo_avance.mxd con todas ellas.
# Las capas se nombran con el prefijo de su parte (Base, Puntos, Áreas, Superficies) para agruparlas fácil.
import os, io, shutil, arcpy

PROY = r"D:\Maestria\Avance2\proyecto_mapas"
GPKG = os.path.join(PROY, "paso", "capas.gpkg")
GDB = os.path.join(PROY, "Mapas_segundo_avance.gdb")
MXD = os.path.join(PROY, "Mapas_segundo_avance.mxd")
RAS = os.path.join(PROY, "raster")
PLANTILLA = r"C:\Program Files (x86)\ArcGIS\Desktop10.8\MapTemplates\Traditional Layouts\LandscapeClassic.mxt"  # plantilla horizontal de ArcMap
arcpy.env.overwriteOutput = True

# Nombre visible de cada capa en el proyecto (de arriba hacia abajo en la tabla de contenido) y si arranca encendida
CAPAS = [
    ("B01_zona_estudio",                  u"Base · Zona de estudio", True),
    ("B04_rios",                          u"Base · Ríos principales", True),
    ("P01_eventos",                       u"Puntos · Eventos 2025–2026 (año, llega al cauce, focos, región)", True),
    ("S03_estaciones_ideam",              u"Superficies · Estaciones IDEAM (Utilizable)", False),
    ("S01_sitios_anomalia",               u"Superficies · Sitios del kriging (anomalía en centroides)", False),
    ("B03_cuencas_seleccionadas",         u"Base · Cuencas seleccionadas (torrencialidad × conectividad)", True),
    ("A02_cuencas_resultados",            u"Áreas · Resultados por cuenca (LISA, residuos, SDM, φ BYM, prioridad, GWR)", False),
    ("A01_cuencas_variables",             u"Áreas · Variables por cuenca (eventos, IC, Vf, lluvia, geología...)", False),
    ("B02_cuencas_orden3_torrencialidad", u"Base · Cuencas de orden 3 por torrencialidad", False),
    ("P02_malla_probabilidad_logistica",  u"Puntos · Probabilidad de la regresión logística", False),
    ("S02_superficie_kriging",            u"Superficies · Kriging de la anomalía (predicción y desviación)", False),
]
RASTERES = [
    ("ic_250m.tif",          u"Superficies · Índice de conectividad (250 m)", False),
    ("kde_5km.tif",          u"Puntos · Densidad de kernel (5 km)", False),
    ("kde_Silverman.tif",    u"Puntos · Densidad de kernel (Silverman)", False),
    ("dtm_200m.tif",         u"Base · Elevación (200 m)", False),
    ("sombreado_200m.tif",   u"Base · Relieve sombreado", True),
]

# 1. La geodatabase ya la escribió el paso 1 (proyecto_mapas_datos.py)

# 2. Proyecto .mxd a partir de la plantilla en blanco de ArcMap
doc = arcpy.mapping.MapDocument(PLANTILLA)
doc.saveACopy(MXD)
del doc
doc = arcpy.mapping.MapDocument(MXD)
df = arcpy.mapping.ListDataFrames(doc)[0]
df.name = u"Segundo avance"
df.spatialReference = arcpy.SpatialReference(32619)
for capa in arcpy.mapping.ListLayers(doc, "", df):
    arcpy.mapping.RemoveLayer(df, capa)

def agregar(ruta, nombre, visible, transparencia=0):
    lyr = arcpy.mapping.Layer(ruta)
    lyr.name = nombre
    lyr.visible = visible
    if transparencia:
        lyr.transparency = transparencia
    arcpy.mapping.AddLayer(df, lyr, "BOTTOM")

for fc, nombre, vis in CAPAS:
    agregar(os.path.join(GDB, fc), nombre, vis, 20 if fc.startswith(("A0", "B02", "B03", "P02", "S02")) else 0)
for tif, nombre, vis in RASTERES:
    agregar(os.path.join(RAS, tif), nombre, vis, 0)

zona = arcpy.mapping.ListLayers(doc, u"Base · Zona de estudio", df)[0]
df.extent = zona.getExtent()
doc.relativePaths = True
doc.title = u"Mapas del segundo avance: movimientos en masa y represamientos"
doc.save()
print("mxd ok " + MXD + " capas: " + str(len(arcpy.mapping.ListLayers(doc, "", df))))
