# ¿Dónde puede un deslizamiento represar un río?

Avance final del curso Análisis Geoespacial (Universidad Nacional de Colombia, sede Medellín).
Ana María Valencia Londoño · Diciembre de 2026

**Datos:** 12 969 movimientos en masa de 2025–2026 en 70 737 km² del norte de los Andes colombianos y 2 444 cuencas conectadas y torrenciales.
**Sistema de coordenadas:** WGS 84 / UTM zona 19N (EPSG:32619).

## Contenido

| Carpeta | Qué tiene |
|---|---|
| [`articulo/`](articulo) | Artículo final (PDF) |
| [`presentacion/`](presentacion) | Diapositivas de la exposición (PDF) |
| [`datos/`](datos) | Eventos, cuencas y entradas de los modelos |
| [`codigos/notebooks/`](codigos/notebooks) | Análisis completo, con resultados y figuras |
| [`codigos/scripts/`](codigos/scripts) | Modelos en R, validaciones, análisis finales y mapas; en `generadores/`, el código que arma los notebooks |
| [`codigos/figuras/`](codigos/figuras) | Mapas y figuras individuales |
| [`codigos/resultados/`](codigos/resultados) | Tablas resumen de los modelos |

## Orden de los análisis

Las rutas parten de la carpeta `codigos/`.

| Paso | Archivo | Qué hace |
|---|---|---|
| 0 | `scripts/01_cargar_capas.py` | Carga el inventario y obtiene un punto por evento |
| 1 | `notebooks/01_puntos_parte1.ipynb` | Exploración y centrografía |
| 2 | `notebooks/02_puntos_parte2.ipynb` | Cuadrantes, vecino más cercano y funciones de distancia |
| 3 | `notebooks/03_puntos_parte3.ipynb` | Focos (DBSCAN, HDBSCAN, K-means) y K no homogénea |
| 4 | `notebooks/04_tabla_cuencas.ipynb` | Tabla de variables por cuenca |
| 5 | `notebooks/05_areas.ipynb` | Moran, LISA, binomial negativa y modelos espaciales (SAR, SEM, SDM) |
| 6 | `notebooks/06_puntos_binomial.ipynb` | Regresión logística de presencias y ausencias |
| 7 | `notebooks/07_superficies.ipynb` | Variograma y kriging de la anomalía de lluvia |
| 8 | `notebooks/08_car_gwr.ipynb` y `scripts/car_inla.R` | Modelos CAR (ICAR, Leroux, BYM) y GWR |
| 9 | `scripts/validacion_areas.py`, `validacion_bym.R`, `comparar_validacion.py` | Validación cruzada espacial |
| 10 | `scripts/analisis_final_represamiento.py` y `bym_depurado.R` | Modelos en secuencia con depuración de variables, llegada al cauce y cuencas candidatas |
| 11 | `scripts/mapa_potencial_represamiento.py` | Mapa de cuencas con potencial de represamiento |
| 12 | `scripts/salidas_modelos.py` y `bym_output.R` | Salida completa (coeficientes, errores, z, p) de cada modelo depurado |
| 13 | `scripts/interpretacion_covariables.py` | Densidad de eventos y llegada al cauce por rangos de cada covariable |
| 14 | `scripts/validacion_bym_depurado.R` y `validacion_depurados.py` | Validación cruzada de los modelos depurados frente a los completos |
| 15 | `scripts/robustez_llegada.py` | Comprueba si el ancho del valle influye en la llegada al cauce |
| 16 | `scripts/figuras_articulo.py` | Figuras de síntesis del artículo: recorrido de cada variable, residuos, validación y regiones |

Los demás scripts son análisis complementarios (proceso gaussiano, MGWR, ceros inflados, estaciones del IDEAM) y mapas.

## Datos

Los datos de entrada de los modelos están en `datos/` (ver su README): eventos como puntos, cuencas con sus variables, vecindad y particiones. Los polígonos originales del inventario no se incluyen porque hacen parte de una tesis en curso. Los scripts leen de `D:\Maestria\Avance2`; para correrlos en otro equipo hay que cambiar esa ruta. Las capas públicas de la zona están en [`1_Primer_Avance/`](../1_Primer_Avance).

## Programas

- **Python:** geopandas, PySAL (esda, libpysal, spreg, mgwr), statsmodels, scikit-learn, scikit-gstat, rasterio.
- **R:** CARBayes, INLA.
