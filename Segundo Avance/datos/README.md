# Datos del segundo avance

Ana María Valencia Londoño. Todas las capas están en WGS 84 / UTM 19N (EPSG:32619).

| Archivo | Elementos | Contenido |
|---|---|---|
| `eventos_puntos.gpkg` | 12 969 puntos | Movimientos en masa fotointerpretados 2025–2026, un punto dentro de cada polígono |
| `cuencas.gpkg` | 2 444 polígonos | Cuencas de orden 3 conectadas y torrenciales, con el conteo de eventos y las variables |
| `zona_estudio.gpkg` | 1 polígono | Ventana de análisis (70 737 km²) |
| `car_datos.csv` | 2 384 filas | Variables estandarizadas de las cuencas con datos completos (entrada de los modelos de áreas) |
| `car_vecinos.csv`, `car_vars.txt` | | Vecindad de 6 vecinos simetrizada y lista de variables, para los modelos CAR en R |
| `particiones.csv` | 2 384 filas | Partición de cada cuenca en la validación cruzada espacial (bloques de 20 km) |

## Campos de `eventos_puntos.gpkg`

| Campo | Significado |
|---|---|
| `ID_pol`, `Anio`, `Mes` | Identificador y fecha de la imagen |
| `Area_m2` | Área del polígono original |
| `ICA_max` | Índice de conectividad máximo dentro del polígono |
| `Orden_auto` | Orden del cauce más cercano |
| `Dist_O4_m` | Distancia al río principal (orden 4 o mayor) |
| `Llega` | Si el depósito llega al cauce: Si (556), No (1 585), Dudoso (65) o vacío (sin revisar) |
| `hdbscan` | Foco asignado por HDBSCAN (−1: ruido) |

Los polígonos originales no se incluyen. En `cuencas.gpkg`, `n_mm` es el número de eventos, `dens_mm` los eventos por km², `Pct_conect` el porcentaje del área conectada y `Vf_mediana` la razón ancho/alto del fondo de valle.
