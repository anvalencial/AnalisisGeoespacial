# Proyecto de QGIS con todas las capas de los mapas del segundo avance, agrupadas por parte del curso
# (Base, Puntos, Áreas, Superficies) y ya simbolizadas con las clases de los mapas.
# Se corre con el Python de QGIS:  "C:\Program Files\QGIS 3.42.1\bin\python-qgis.bat" proyecto_mapas_qgis.py
# Resultado: proyecto_mapas/Mapas_segundo_avance.qgz (rutas relativas: la carpeta se puede mover entera).
import os
from qgis.core import (QgsApplication, QgsProject, QgsVectorLayer, QgsRasterLayer, QgsCoordinateReferenceSystem,
                       QgsCategorizedSymbolRenderer, QgsRendererCategory, QgsSymbol, QgsGraduatedSymbolRenderer,
                       QgsClassificationQuantile, QgsGradientColorRamp, QgsSingleBandPseudoColorRenderer,
                       QgsStyle, QgsSingleBandGrayRenderer, QgsContrastEnhancement, QgsRasterShader,
                       QgsColorRampShader, QgsSimpleFillSymbolLayer, QgsFillSymbol, QgsLineSymbol, QgsMarkerSymbol)
from qgis.PyQt.QtGui import QColor

QgsApplication.setPrefixPath(r"C:\Program Files\QGIS 3.42.1\apps\qgis", True)
app = QgsApplication([], False); app.initQgis()
P = r"D:\Maestria\Avance2\proyecto_mapas"
GDB = os.path.join(P, "Mapas_segundo_avance.gdb"); RAS = os.path.join(P, "raster")
pr = QgsProject.instance(); pr.setCrs(QgsCoordinateReferenceSystem("EPSG:32619"))
pr.setTitle("Mapas del segundo avance: movimientos en masa y represamientos")
raiz = pr.layerTreeRoot()
grupos = {g: raiz.addGroup(g) for g in ["Base", "Puntos", "Áreas", "Superficies", "Rásteres de fondo"]}

def vec(capa, nombre, grupo, visible=False, opacidad=1.0):
    l = QgsVectorLayer(f"{GDB}|layername={capa}", nombre, "ogr")
    assert l.isValid(), capa
    l.setOpacity(opacidad); pr.addMapLayer(l, False)
    nodo = grupos[grupo].addLayer(l); nodo.setItemVisibilityChecked(visible); nodo.setExpanded(False)
    return l

def ras(f, nombre, grupo, visible=False):
    l = QgsRasterLayer(os.path.join(RAS, f), nombre); assert l.isValid(), f
    pr.addMapLayer(l, False); n = grupos[grupo].addLayer(l); n.setItemVisibilityChecked(visible)
    return l

def categorias(l, campo, colores, borde=False):
    cats = []
    for valor, color in colores.items():
        s = QgsSymbol.defaultSymbol(l.geometryType()); s.setColor(QColor(color))
        if l.geometryType() == 2 and not borde: s.symbolLayer(0).setStrokeStyle(0)
        if l.geometryType() == 0: s.setSize(1.2)
        cats.append(QgsRendererCategory(valor, s, str(valor)))
    l.setRenderer(QgsCategorizedSymbolRenderer(campo, cats))

def graduado(l, campo, c1, c2, n=5, c3=None):
    s = QgsSymbol.defaultSymbol(l.geometryType())
    if l.geometryType() == 2: s.symbolLayer(0).setStrokeStyle(0)
    if l.geometryType() == 0: s.setSize(1.4)
    r = QgsGraduatedSymbolRenderer(campo); r.setSourceSymbol(s)
    rampa = QgsGradientColorRamp(QColor(c1), QColor(c2))
    if c3: rampa = QgsGradientColorRamp(QColor(c1), QColor(c3)); rampa.setStops([__import__("qgis.core", fromlist=["QgsGradientStop"]).QgsGradientStop(0.5, QColor(c2))])
    r.setSourceColorRamp(rampa); r.setClassificationMethod(QgsClassificationQuantile())
    r.updateClasses(l, n); l.setRenderer(r)

def pseudocolor(l, rampa_nombre, invertir=False):
    st = l.dataProvider().bandStatistics(1)
    rampa = QgsStyle.defaultStyle().colorRamp(rampa_nombre)
    if invertir: rampa.invert()
    sh = QgsColorRampShader(st.minimumValue, st.maximumValue, rampa); sh.classifyColorRamp(7)
    rs = QgsRasterShader(); rs.setRasterShaderFunction(sh)
    l.setRenderer(QgsSingleBandPseudoColorRenderer(l.dataProvider(), 1, rs))

# ---- Base ----
z = vec("B01_zona_estudio", "Zona de estudio", "Base", True)
z.setRenderer(z.renderer().clone()); z.renderer().setSymbol(QgsFillSymbol.createSimple({"color": "0,0,0,0", "outline_color": "40,40,40", "outline_width": "0.5"}))
r = vec("B04_rios", "Ríos principales", "Base", True)
r.renderer().setSymbol(QgsLineSymbol.createSimple({"color": "70,130,190", "width": "0.35"}))
sel = vec("B03_cuencas_seleccionadas", "Cuencas seleccionadas (torrencialidad × conectividad)", "Base", True, 0.85)
categorias(sel, "Torr_Conect", {"Torrencialidad media · conectividad alta": "#f6d18b", "Torrencialidad media · conectividad muy alta": "#e8a33d",
                                "Torrencialidad alta · conectividad alta": "#d0614a", "Torrencialidad alta · conectividad muy alta": "#8e1f1f"})
t = vec("B02_cuencas_orden3_torrencialidad", "Cuencas de orden 3 por torrencialidad", "Base", False, 0.8)
categorias(t, "Torrencialidad", {"Baja · creciente": "#d9e6c3", "Media · inundación de detritos": "#f2b45c", "Alta · flujo de detritos": "#b2182b"})

# ---- Puntos ----
ev = vec("P01_eventos", "Eventos 2025–2026 (llega al cauce)", "Puntos", True)
categorias(ev, "Llega_cauce", {"Sí": "#c0392b", "No": "#2e6da4", "Sin dato": "#9a9a9a"})
m = vec("P02_malla_probabilidad_logistica", "Probabilidad de la regresión logística", "Puntos", False, 0.85)
graduado(m, "prob", "#fff5eb", "#7f2704", 5)

# ---- Áreas ----
a2 = vec("A02_cuencas_resultados", "Resultados por cuenca (LISA, SDM, BYM, GWR)", "Áreas", False, 0.9)
categorias(a2, "Prioritaria_BYM", {"Sí (20 % prioritario)": "#b2182b", "No": "#e9e6df"})
a1 = vec("A01_cuencas_variables", "Variables por cuenca (densidad de eventos)", "Áreas", False, 0.9)
graduado(a1, "Tasa_eventos_km2", "#fff7ec", "#990000", 6)

# ---- Superficies ----
e = vec("S03_estaciones_ideam", "Estaciones IDEAM (utilizable)", "Superficies", False)
categorias(e, "Utilizable", {"Sí": "#1b7837", "No": "#999999"})
s1 = vec("S01_sitios_anomalia", "Sitios del kriging (anomalía de lluvia, %)", "Superficies", False)
graduado(s1, "Anomalia_lluvia_pct", "#b2182b", "#f7f7f7", 6, "#2166ac")
k = vec("S02_superficie_kriging", "Kriging de la anomalía de lluvia (%)", "Superficies", False, 0.85)
graduado(k, "anomalia", "#b2182b", "#f7f7f7", 7, "#2166ac")

# ---- Rásteres ----
ic = ras("ic_250m.tif", "Índice de conectividad (250 m)", "Superficies"); pseudocolor(ic, "Viridis")
for f, n in [("kde_5km.tif", "Densidad de kernel (5 km)"), ("kde_Silverman.tif", "Densidad de kernel (Silverman, 14.7 km)")]:
    pseudocolor(ras(f, n, "Puntos"), "Magma")
dtm = ras("dtm_200m.tif", "Elevación (200 m)", "Rásteres de fondo"); pseudocolor(dtm, "Spectral", invertir=True); dtm.setOpacity(0.55)
hs = ras("sombreado_200m.tif", "Relieve sombreado", "Rásteres de fondo", True)
hs.setRenderer(QgsSingleBandGrayRenderer(hs.dataProvider(), 1)); hs.renderer().setContrastEnhancement(QgsContrastEnhancement(hs.dataProvider().dataType(1)))
hs.renderer().contrastEnhancement().setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum); hs.renderer().contrastEnhancement().setMinimumValue(1); hs.renderer().contrastEnhancement().setMaximumValue(255)

pr.writeEntry("Paths", "/Absolute", False)
salida = os.path.join(P, "Mapas_segundo_avance.qgz")
ok = pr.write(salida)
print("proyecto:", salida, ok, "| capas:", len(pr.mapLayers()))
for g, nodo in grupos.items(): print(" ", g, ":", [c.name() for c in nodo.children()])
app.exitQgis()
