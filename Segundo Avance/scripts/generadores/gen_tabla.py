import sys
from comun_nb import SETUP, nuevo, guardar

nb, C, md, code = nuevo(r"""
# Segundo Avance · Tabla de cuencas (insumo del análisis de áreas)
**¿Dónde puede un deslizamiento represar un río?** · Ana María Valencia Londoño · Análisis Geoespacial

Se arma **una fila por cuenca** (2 444 cuencas conectadas y torrenciales) con:

| Bloque | Variables | Fuente |
|---|---|---|
| Respuesta | Número de movimientos en masa y área movilizada | `MenM_2025_2026` |
| Morfometría y valle | Pendiente, relieve, hipsometría, curvaturas, drenaje, Vf, ancho, profundidad, flancos | Ya calculadas en la capa de cuencas |
| Conectividad | % del área conectada, probabilidad media de llegada | Ya calculadas en la capa de cuencas |
| Lluvia | Media anual 1981–2025 y anomalía del período de los eventos | CHIRPS v3 mensual en el centroide |
| Geología | % del área en cada grupo de roca y grupo dominante | Atlas Geológico 2020 (1:500 000) |
| Estructura | Densidad de fallas y distancia a la falla más cercana | Atlas Geológico 2020 |
| Accesibilidad | Densidad de vías (control del sesgo de registro) | IGAC 1:500 000 |

La tabla se guarda en `salidas/cuencas_tabla.gpkg` (para mapas en ArcGIS) y `salidas/cuencas_tabla.csv`.
""")

code(SETUP)

code(r"""
P = Path(r"D:\Maestria_represamientos\Maestria\Proyecto_Geoespacial\datos")
cuencas = gpd.read_file(GDB, layer="cuencas")
puntos = gpd.read_file(GDB, layer="MenM_puntos")
zona = gpd.read_file(GDB, layer="zona_estudio")
print(f"{len(cuencas)} cuencas | ID_Salida único: {cuencas.ID_Salida.is_unique}")
tabla = cuencas[["ID_Salida", "Area_km2", "geometry"]].copy()
""")

md(r"""
## 1. Variable respuesta: movimientos en masa por cuenca
Mismos eventos que en el análisis de puntos (sin repetidos). Además del número, se suma el área de los polígonos: el **área movilizada** distingue una cuenca con muchos deslizamientos pequeños de una con pocos grandes.
""")

code(r"""
mm = puntos[~puntos.geometry.to_wkb().duplicated()]
union = gpd.sjoin(mm[["Area_m2", "Pre_etiq", "geometry"]], cuencas[["ID_Salida", "geometry"]], predicate="within")
resp = union.groupby("ID_Salida").agg(n_mm=("Area_m2", "size"),
                                      area_mov_m2=("Area_m2", "sum"),
                                      n_llega=("Pre_etiq", lambda s: (s == "Probable Si").sum()))
tabla = tabla.merge(resp, on="ID_Salida", how="left")
tabla[["n_mm", "area_mov_m2", "n_llega"]] = tabla[["n_mm", "area_mov_m2", "n_llega"]].fillna(0)
tabla["dens_mm"] = tabla["n_mm"] / tabla["Area_km2"]
print(f"Eventos en cuencas: {int(tabla.n_mm.sum())} | cuencas sin eventos: {(tabla.n_mm == 0).sum()} ({(tabla.n_mm == 0).mean():.0%})")
print(f"Media {tabla.n_mm.mean():.2f} | varianza {tabla.n_mm.var():.2f}  -> si varianza >> media, hay sobredispersión")
""")

md(r"""
## 2. Morfometría, valle y conectividad
Ya vienen calculadas en la capa de cuencas (160 columnas). Aquí se toma una lista de **candidatas**: no todas entrarán al modelo. Edita la lista si quieres agregar o quitar alguna; la selección final se hace con la colinealidad, en el notebook de áreas.
""")

code(r"""
CANDIDATAS = {
    "Pend_media_grados": "Pendiente media (°)",
    "Relieve_m": "Relieve (m)",
    "Indice_Melton": "Índice de Melton",
    "Integral_Hipsometrica": "Integral hipsométrica",
    "Z_media_m": "Elevación media (m)",
    "Densidad_Drenaje_Dd": "Densidad de drenaje (km/km²)",
    "Curv_Plano_media": "Curvatura en planta media",
    "Curv_Perfil_media": "Curvatura de perfil media",
    "Rugosidad_3x3_m": "Rugosidad (m)",
    "Pct_conect": "% del área conectada (IC)",
    "P_media": "Probabilidad media de llegada al cauce",
    "Vf_mediana": "Vf mediano (ancho/alto del valle)",
    "Ancho50_mediana_m": "Ancho del valle a 50 m (m)",
    "Prof_Valle_mediana_m": "Profundidad del valle (m)",
    "Pend_Flancos_mediana": "Pendiente de los flancos (°)",
}
tabla = tabla.merge(cuencas[["ID_Salida"] + list(CANDIDATAS)], on="ID_Salida", how="left")
faltantes = tabla[list(CANDIDATAS)].isna().sum()
print("Valores faltantes:"); print(faltantes[faltantes > 0].to_string())
""")

md(r"""
**Faltantes en las variables del valle:** algunas cuencas no tienen secciones transversales. Un modelo no acepta valores vacíos, así que hay que decidir: quitar esas cuencas, rellenar con la mediana o no usar esa variable. Se decide en el notebook de áreas; aquí solo se reportan.
""")

md(r"""
## 3. Lluvia (CHIRPS v3 mensual en el centroide de cada cuenca)
- **Lluvia media anual (1981–2025):** el clima de largo plazo. 2026 no entra porque está incompleto.
- **Anomalía del período de los eventos (%):** cuánto más (o menos) llovió entre `INICIO` y `FIN` frente a lo normal **para esos mismos meses** en esa cuenca. Así no se confunde "zona lluviosa" con "período excepcional".

Ajusta `INICIO` y `FIN` si las fechas de mapeo empiezan después.
""")

code(r"""
INICIO, FIN = "2025-01", "2026-06"

ll = pd.read_csv(r"D:\Maestria\Avance2\lluvia\CHIRPSv3_mensual_centroides_1981_2026.csv",
                 usecols=["ID_Salida", "fecha_mes", "anio", "mes", "chirps_v3_mm_mes"])
anual = ll[ll.anio <= 2025].groupby(["ID_Salida", "anio"]).chirps_v3_mm_mes.sum()
lluvia_media = anual.groupby("ID_Salida").mean().rename("Lluvia_media_anual_mm")

# Lo normal para cada mes del período = promedio de ese mes calendario en 1981-2024
normal_mes = ll[ll.anio <= 2024].groupby(["ID_Salida", "mes"]).chirps_v3_mm_mes.mean()
periodo = ll[(ll.fecha_mes >= INICIO) & (ll.fecha_mes <= FIN)]
obs = periodo.groupby("ID_Salida").chirps_v3_mm_mes.sum()
esperado = periodo.join(normal_mes.rename("normal"), on=["ID_Salida", "mes"]).groupby("ID_Salida").normal.sum()
anomalia = ((obs - esperado) / esperado * 100).rename("Anomalia_lluvia_pct")

tabla = tabla.merge(lluvia_media, on="ID_Salida", how="left").merge(anomalia, on="ID_Salida", how="left")
print(f"Meses del período: {periodo.fecha_mes.nunique()} ({INICIO} a {FIN})")
print(tabla[["Lluvia_media_anual_mm", "Anomalia_lluvia_pct"]].describe().round(1).to_string())
print(f"\nCorrelación entre las dos: {tabla.Lluvia_media_anual_mm.corr(tabla.Anomalia_lluvia_pct):.2f}")
""")

md(r"""
## 4. Geología (Atlas 1:500 000)
Se agrupan las unidades según `GRUPOS`. Por defecto: los 4 grupos por origen, y los depósitos (1.5 % del área) con la sedimentaria. **Si llenas `Grupo_nuevo` en `geologia/unidades_atlas_en_cuencas.csv`, cambia este diccionario y vuelve a correr.**

Se calcula el % del área de cada cuenca en cada grupo y el grupo dominante. La sedimentaria es la **referencia**: su columna existe en la tabla, pero no entra al modelo (trampa de las variables dummy).
""")

code(r"""
GRUPOS = {
    "Sedimentaria": "Sedimentaria",
    "Depósito aluvial": "Sedimentaria",
    "Depósito coluvial y abanico": "Sedimentaria",
    "Otros depósitos cuaternarios": "Sedimentaria",
    "Volcánica y volcanoclástica": "Volcanica",
    "Ígnea intrusiva": "Ignea",
    "Metamórfica": "Metamorfica",
}
REFERENCIA = "Sedimentaria"

geo = gpd.read_file(P / "03_poligonos" / "geologia_fallas.gpkg", layer="geologia_atlas2020")[["Grupo_roca", "geometry"]]
geo["Grupo"] = geo["Grupo_roca"].map(GRUPOS)
inter = gpd.overlay(cuencas[["ID_Salida", "geometry"]], geo[["Grupo", "geometry"]], how="intersection")
inter["km2"] = inter.area / 1e6
pct = inter.pivot_table(index="ID_Salida", columns="Grupo", values="km2", aggfunc="sum", fill_value=0)
pct = pct.div(pct.sum(axis=1), axis=0) * 100
dominante = pct.idxmax(axis=1).rename("Geo_dominante")
pct.columns = [f"Pct_{c}" for c in pct.columns]
tabla = tabla.merge(pct, on="ID_Salida", how="left").merge(dominante, on="ID_Salida", how="left")
print("Cuencas por grupo dominante:"); print(tabla.Geo_dominante.value_counts().to_string())

# Dummies del grupo dominante, sin la referencia
dummies = pd.get_dummies(tabla["Geo_dominante"], prefix="Geo", dtype=int).drop(columns=f"Geo_{REFERENCIA}")
tabla = pd.concat([tabla, dummies], axis=1)
print("\nDummies creadas (referencia = " + REFERENCIA + "):", list(dummies.columns))
""")

md(r"""
## 5. Fallas
- **Densidad de fallas:** km de falla dentro de la cuenca / área de la cuenca.
- **Distancia a la falla más cercana** desde el centroide: muchas cuencas no tienen ninguna falla adentro (densidad 0), y la distancia sí distingue si la falla está a 200 m o a 20 km.
""")

code(r"""
fallas = gpd.read_file(P / "03_poligonos" / "geologia_fallas.gpkg", layer="fallas_atlas2020")[["geometry"]]
inter_f = gpd.overlay(fallas, cuencas[["ID_Salida", "geometry"]], how="intersection", keep_geom_type=True)
km_f = (inter_f.length / 1e3).groupby(inter_f.ID_Salida).sum()
tabla["Dens_fallas"] = tabla.ID_Salida.map(km_f).fillna(0) / tabla.Area_km2

centroides = tabla.geometry.representative_point()
tabla["Dist_falla_km"] = gpd.GeoSeries(centroides, crs=tabla.crs).distance(fallas.union_all()) / 1e3
print(f"Cuencas con alguna falla adentro: {(tabla.Dens_fallas > 0).sum()} de {len(tabla)}")
print(tabla[["Dens_fallas", "Dist_falla_km"]].describe().round(2).to_string())
""")

md(r"""
## 6. Vías
La densidad de vías no explica la susceptibilidad: se incluye como **control**. En octubre se vio que los inventarios dependen de la accesibilidad. Con la fotointerpretación debería pesar menos, y es justo lo que se puede comprobar.
""")

code(r"""
vias = gpd.read_file(P / "03_poligonos" / "vias_igac.gpkg", layer="vias_igac_500k")[["geometry"]]
inter_v = gpd.overlay(vias, cuencas[["ID_Salida", "geometry"]], how="intersection", keep_geom_type=True)
km_v = (inter_v.length / 1e3).groupby(inter_v.ID_Salida).sum()
tabla["Dens_vias"] = tabla.ID_Salida.map(km_v).fillna(0) / tabla.Area_km2
print(f"Cuencas con alguna vía: {(tabla.Dens_vias > 0).sum()} de {len(tabla)}")
""")

md("## 7. Revisión y guardado")

code(r"""
print(f"Tabla final: {tabla.shape[0]} cuencas × {tabla.shape[1]} columnas")
nulos = tabla.drop(columns="geometry").isna().sum()
print("Columnas con faltantes:"); print(nulos[nulos > 0].to_string() if (nulos > 0).any() else "ninguna")

tabla.to_file(SALIDAS / "cuencas_tabla.gpkg", layer="cuencas_tabla", driver="GPKG")
tabla.drop(columns="geometry").to_csv(SALIDAS / "cuencas_tabla.csv", index=False)
print("Guardado en", SALIDAS)
tabla.drop(columns="geometry").describe().T.round(2)
""")

code(r"""
# Una mirada rápida: ¿cómo se relaciona cada variable con la densidad de eventos? (correlación de Spearman)
num = tabla.drop(columns=["geometry", "ID_Salida", "Geo_dominante"]).select_dtypes("number")
rel = num.corr(method="spearman")["dens_mm"].drop(["dens_mm", "n_mm", "area_mov_m2", "n_llega"]).sort_values()
fig, ax = plt.subplots(figsize=(7, 7))
ax.barh(rel.index, rel.values, color=np.where(rel.values > 0, "#993C1D", "#185FA5"))
ax.axvline(0, c="k", lw=0.6); ax.set_xlabel("Correlación de Spearman con la densidad de eventos")
ax.set_title("Primera exploración de las variables")
plt.tight_layout(); plt.savefig(FIG / "a01_correlaciones.png", dpi=200, bbox_inches="tight")
""")

md("""
**Mi interpretación:**
- _¿Qué variables tienen la relación más fuerte con la densidad de eventos? ¿Tiene sentido geomorfológico?_
- _¿La densidad de vías aparece relacionada? ¿Qué significaría?_
- _Ojo: esto es una correlación de a una variable; el modelo de áreas las considera todas juntas._
""")

guardar(nb, C, sys.argv[1])
