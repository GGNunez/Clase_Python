# PROYECTO 2
# Pyhton para atmósfera
# 9 de diciembre de 2026
# Gael E. García Núñez

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature

carpeta = Path.home() / "Downloads"
ds1 = xr.open_dataset ( carpeta / "data_stream-moda_stepType-avgad.nc")
ds2 = xr.open_dataset ( carpeta / "data_stream-moda_stepType-avgua.nc")

# Conversiones
tp = ds1["tp"] * 1000
tp.attrs["units"] = "mm/día"
tp.attrs["long_name"] = "Precipitación"

# Referencia
tp_ref = tp.sel(valid_time=slice("1991-01-01", "2020-12-31"))

# PARTE 1

# 1. Climatología mensual
clim = tp_ref.groupby("valid_time.month").mean()
print(clim.dims, clim.shape)

# Mapas
p = clim.plot(
    col="month", col_wrap=4,
    cmap="YlGnBu",
    vmin=0, vmax=float(clim.max()),
    transform=ccrs.PlateCarree(), #ajustar sistema de coordenadas
    subplot_kws={"projection": ccrs.PlateCarree()},
    cbar_kwargs={"label": "Precipitación (mm/día)", "shrink": 0.8},
    figsize=(16, 10),
)

# Costas y fronteras
for ax in p.axs.flat:
    ax.coastlines(linewidth=0.6)
    ax.add_feature(cfeature.BORDERS, linewidth=0.4)

plt.suptitle("Climatología mensual de precipitación, ERA5 (1991–2020)", y=1.02)
plt.show()

# 2. Mes más lluvioso

mes_max = clim.idxmax("month")
print(mes_max.dims, mes_max.shape)

fig, ax = plt.subplots(
    figsize=(9, 6),
    subplot_kw={"projection": ccrs.PlateCarree()}
)

levels = np.arange(0.5, 13.5, 1) #asignar un color a cada mes
im = mes_max.plot(
    ax=ax,
    levels=levels,
    cmap="twilight_shifted",  # mapa cíclico ya que diciembre y enero están juntos
    transform=ccrs.PlateCarree(),
    add_colorbar=False,
)

# Ajustar barra de color
meses = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
cbar = plt.colorbar(im, ax=ax, ticks=range(1, 13), shrink=0.8, pad=0.03)
cbar.ax.set_yticklabels(meses)
cbar.set_label("Mes más lluvioso")

# Figura
ax.coastlines(linewidth=0.6)
ax.add_feature(cfeature.BORDERS, linewidth=0.4)
ax.set_title("Mes más lluvioso, ERA5 (1991–2020)")
plt.show()

# 4. Regiones
regiones = {
    "A_noroeste": dict(lat=(29.0,26.5), lon=(-109.0,-107.0)),
    "B_sur": dict(lat=(17.5,16.0), lon=(-93.0,-92.0)),
}

# 5. Series de tiempo

def serie_regional(tp,lat,lon):
    """Promedio ponderado por cos(lat) de una región, en unidades de mm/día"""
    sub = tp.sel(latitude=slice(*lat), longitude=slice(*lon))
    pesos = np.cos(np.deg2rad(sub.latitude))
    return sub.weighted(pesos).mean(["latitude","longitude"])

serie_A = serie_regional(tp, **regiones["A_noroeste"])
serie_B = serie_regional(tp, **regiones["B_sur"])

# Verificación
print(serie_A.dims, serie_A.shape)
print(serie_B.dims, serie_B.shape)
print(float(serie_A.mean()), float(serie_B.mean()))

# Gráfica
fig, axs = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
serie_A.plot(ax=axs[0], color="firebrick")
axs[0].set_title("Región A (noroeste)")
serie_B.plot(ax=axs[1], color="navy")
axs[1].set_title("Región B (sur)")
for ax in axs:
    ax.set_ylabel("Precipitación (mm/día)")
    ax.set_xlabel("")
axs[1].set_xlabel("Año")
plt.suptitle("Precipitación mensual regional, ERA5 (1991–2024)")
plt.tight_layout()
plt.show()

# 6. Ciclo anual
def climatologia_regional(serie):
    """Climatología (12 valores, mm/día) con el periodo de referencia 1991-2020."""
    ref = serie.sel(valid_time=slice("1991-01-01", "2020-12-31"))
    return ref.groupby("valid_time.month").mean()

clim_A = climatologia_regional(serie_A)
clim_B = climatologia_regional(serie_B)

fig, axs = plt.subplots(1, 2, figsize=(14, 5))
for ax, serie, clim_r, nombre in zip(
        axs, [serie_A, serie_B], [clim_A, clim_B],
        ["Región A (noroeste)", "Región B (sur)"]):

    # Graficar año por año usando groupby
    for year, g in serie.groupby("valid_time.year"):
        ax.plot(g["valid_time.month"], g.values, color="gray", alpha=0.4, linewidth=0.9)

    ax.plot(clim_r.month, clim_r.values, color="red", linewidth=3,
            marker="o", label="Climatología 1991–2020")

    # Promedio y línea base (pregunta 8)
    linea = float(clim_r.mean())
    ax.axhline(linea, color="blue", linestyle="--", linewidth=2,
               label=f"Promedio climatología = {linea:.2f} mm/día")

    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(meses)
    ax.set_title(nombre)
    ax.set_ylabel("Precipitación (mm/día)")
    ax.legend()

plt.suptitle("Ciclo anual de la precipitación, 34 años (gris) y climatología (rojo)")
plt.tight_layout()
plt.show()

for nombre, clim_r in [("A", clim_A), ("B", clim_B)]:
    linea = float(clim_r.mean())
    meses_lluvia = clim_r.month.values[clim_r.values > linea]
    print(f"Región {nombre}: umbral = {linea:.2f} mm/día")
    print("  Meses de lluvia:", [meses[m - 1] for m in meses_lluvia])
    print("  Número de meses:", len(meses_lluvia))

# 9. Índices de precipitación

# Conversión de series y climatologías
serie_A_mm = serie_A * serie_A.valid_time.dt.days_in_month
serie_B_mm = serie_B * serie_B.valid_time.dt.days_in_month

clim_A_mm = climatologia_regional(serie_A_mm)
clim_B_mm = climatologia_regional(serie_B_mm)

# Cálculo de índices
def indices(clim):
    tri = (clim.pad(month=(2, 0), mode="wrap")  # Se usa wrap para agregar los últimos 2 meses al inicio
               .rolling(month=3).sum()
               .isel(month=slice(2, None)))

    def nombre_tri(fin):                       
        ini = (int(fin) - 3) % 12             
        return f"{meses[ini]}–{meses[int(fin) - 1]}"

    m_max, m_min = int(clim.idxmax("month")), int(clim.idxmin("month"))
    t_max, t_min = int(tri.idxmax("month")), int(tri.idxmin("month"))

    return {
        "Precipitación anual (mm/año)":   float(clim.sum()),
        "Mes más lluvioso":               meses[m_max - 1],
        "Valor mes más lluvioso (mm/mes)": float(clim.max()),
        "Mes más seco":                   meses[m_min - 1],
        "Valor mes más seco (mm/mes)":    float(clim.min()),
        "Trimestre más lluvioso":         nombre_tri(t_max),
        "Valor trimestre más lluvioso (mm)": float(tri.max()),
        "Trimestre más seco":             nombre_tri(t_min),
        "Valor trimestre más seco (mm)":  float(tri.min()),
        "Estacionalidad (CV, %)":         float(clim.std() / clim.mean() * 100),
        "Fracción jun–sep (%)":           float(clim.sel(month=slice(6, 9)).sum() / clim.sum() * 100),
    }

idx_A = indices(clim_A_mm)
idx_B = indices(clim_B_mm)

tabla = pd.DataFrame({"Región A (noroeste)": idx_A, "Región B (sur)": idx_B})
print(tabla.round(1))

# 10. Tabla con los índices
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.axis("off")
t = ax.table(cellText=tabla.values,
             rowLabels=tabla.index,
             colLabels=tabla.columns,
             loc="center", cellLoc="center")
t.auto_set_font_size(False)
t.set_fontsize(10)
t.scale(1, 1.5)
t.auto_set_column_width([-1, 0, 1])   # incluye la columna de etiquetas
plt.title("Índices de precipitación, ERA5 (1991–2020)", pad=10)
plt.show()

# 14. Anomalías mensuales
def anomalia(serie, clim):
    """Serie menos la climatología de su mes (mm/día)."""
    return serie.groupby("valid_time.month") - clim

anom_A = anomalia(serie_A, clim_A)
anom_B = anomalia(serie_B, clim_B)

# Gráfica original vs anomalías
fig, axs = plt.subplots(2, 2, figsize=(15, 7), sharex=True)

for col, (serie, anom, nombre, color) in enumerate([
        (serie_A, anom_A, "Región A (noroeste)", "firebrick"),
        (serie_B, anom_B, "Región B (sur)",       "navy")]):

    serie.plot(ax=axs[0, col], color=color)
    axs[0, col].set_title(nombre)
    axs[0, col].set_ylabel("Serie original (mm/día)")

    anom.plot(ax=axs[1, col], color=color)
    axs[1, col].axhline(0, color="black", linewidth=1)
    axs[1, col].set_ylabel("Anomalía (mm/día)")
    axs[1, col].set_xlabel("Año")

plt.suptitle("Precipitación mensual y anomalías respecto a 1991–2020, ERA5")
plt.tight_layout()
plt.show()

# 16. Medias móviles
def medias_moviles(anom):
    mm12 = anom.rolling(valid_time=12, center=True).mean()
    mm24 = anom.rolling(valid_time=24, center=True).mean()
    return mm12, mm24

mm12_A, mm24_A = medias_moviles(anom_A)
mm12_B, mm24_B = medias_moviles(anom_B)

fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)

for ax, anom, mm12, mm24, nombre in zip(
        axs,
        [anom_A, anom_B],
        [mm12_A, mm12_B],
        [mm24_A, mm24_B],
        ["Región A (noroeste)", "Región B (sur)"]):

    ax.plot(anom.valid_time, anom.values, color="lightgray", linewidth=1,
            label="Anomalía mensual")
    ax.plot(mm12.valid_time, mm12.values, color="tab:blue", linewidth=2,
            label="Media móvil 12 meses")
    ax.plot(mm24.valid_time, mm24.values, color="tab:red", linewidth=2,
            label="Media móvil 24 meses")
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(nombre)
    ax.set_ylabel("Anomalía (mm/día)")
    ax.legend(loc="upper right", ncol=3, fontsize=9)

axs[1].set_xlabel("Año")
plt.suptitle("Anomalías mensuales y medias móviles de 12 y 24 meses, ERA5")
plt.tight_layout()
plt.show()

# 18. Precipitación anual
def anual(serie_mm):
    """Suma de los 12 meses de cada año (mm/año)."""
    return serie_mm.groupby("valid_time.year").sum()

anual_A = anual(serie_A_mm)
anual_B = anual(serie_B_mm)

for nombre, a in [("A (noroeste)", anual_A), ("B (sur)", anual_B)]:
    y_max, y_min = int(a.idxmax("year")), int(a.idxmin("year"))
    print(f"Región {nombre}")
    print(f"  Más lluvioso: {y_max}  ({float(a.sel(year=y_max)):.0f} mm/año)")
    print(f"  Más seco:     {y_min}  ({float(a.sel(year=y_min)):.0f} mm/año)")
    print(f"  Promedio 1991-2024: {float(a.mean()):.0f} mm/año")

# PARTE 2

from scipy import stats

# 2. Cálculos estadísticos

def estadisticos(x):
    v = x.values
    return {
        "Promedio": float(np.mean(v)),
        "Mediana":  float(np.median(v)),
        "Asimetría": float(stats.skew(v)),
    }

tabla_dist = pd.DataFrame({
    "A mensual (mm/día)": estadisticos(serie_A),
    "B mensual (mm/día)": estadisticos(serie_B),
    "A anual (mm/año)":   estadisticos(anual_A),
    "B anual (mm/año)":   estadisticos(anual_B),
}).round(2)

print(tabla_dist)

# Exportar tabla
fig, ax = plt.subplots(figsize=(9, 2.5))
ax.axis("off")

t = ax.table(
    cellText=tabla_dist.map(lambda v: f"{v:.2f}").values,   # pandas < 2.1: .applymap
    rowLabels=tabla_dist.index,
    colLabels=tabla_dist.columns,
    loc="center", cellLoc="center",
)
t.auto_set_font_size(False)
t.set_fontsize(10)
t.scale(1, 1.6)
t.auto_set_column_width([-1, 0, 1, 2, 3])   # -1 es la columna de etiquetas de fila

# Encabezados en negritas con fondo gris claro
for (fila, col), celda in t.get_celld().items():
    if fila == 0 or col == -1:
        celda.set_text_props(fontweight="bold")
        celda.set_facecolor("#e8e8e8")

plt.title("Estadísticos de las series mensuales y anuales, ERA5 (1991-2024)", pad=10)
plt.show()

# 3. Histogramas
fig, axs = plt.subplots(2, 2, figsize=(13, 8))

casos = [
    (serie_A,  'Región A (noroeste), mensual', 'mm/día',  'firebrick', 20, axs[0, 0]),
    (serie_B,  'Región B (sur), mensual',      'mm/día',  'navy',      20, axs[0, 1]),
    (anual_A,  'Región A (noroeste), anual',   'mm/año',  'firebrick', 10, axs[1, 0]),
    (anual_B,  'Región B (sur), anual',        'mm/año',  'navy',      10, axs[1, 1]),
]

for datos, titulo, unidad, color, bins, ax in casos:
    est = estadisticos(datos)

    datos.plot.hist(ax=ax, bins=bins, color=color, alpha=0.7, edgecolor='white')
    ax.axvline(est['Promedio'], color='black', linestyle='-',  linewidth=2,
               label=f"Promedio = {est['Promedio']:.2f}")
    ax.axvline(est['Mediana'],  color='gold',  linestyle='--', linewidth=2,
               label=f"Mediana = {est['Mediana']:.2f}")

    ax.set_title(f"{titulo}\nAsimetría = {est['Asimetría']:.2f}")
    ax.set_xlabel(f'Precipitación ({unidad})')
    ax.set_ylabel('Frecuencia')
    ax.legend(fontsize=9)

plt.suptitle('Distribución de la precipitación regional, ERA5 (1991-2024)')
plt.tight_layout()
plt.savefig('histogramas.png', dpi=200, bbox_inches='tight')
plt.show()

# 6. Serie anual
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

for ax, a, nombre, color in zip(axs, [anual_A, anual_B],
                                ['Región A (noroeste)', 'Región B (sur)'],
                                ['firebrick', 'navy']):
    ax.plot(a.year, a.values, color=color, marker='o', linewidth=1.5)
    ax.set_title(nombre)
    ax.set_ylabel("Precipitación (mm/año)")
    ax.grid(alpha=0.3)

axs[1].set_xlabel("Año")
plt.suptitle("Precipitación anual regional, ERA5 (1991-2024)")
plt.tight_layout()
plt.show()

# 7. Regresión lineal

regs = {} # lista con valores para las siguientes preguntas

fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

for ax, a, nombre, color in zip(axs, [anual_A, anual_B],
                                ['Región A (noroeste)', 'Región B (sur)'],
                                ['firebrick', 'navy']):
    x = a['year'].values
    y = a.values
    reg = stats.linregress(x, y)
    recta = reg.intercept + reg.slope * x
    regs[nombre] = reg

    ax.plot(x, y, color=color, marker='o', linewidth=1.5, label='Serie anual')
    ax.plot(x, recta, color='black', linestyle='--', linewidth=2,
            label=f'Recta: {reg.slope:.2f} mm/año (p = {reg.pvalue:.3f})')
    ax.set_title(nombre)
    ax.set_ylabel("Precipitación (mm/año)")
    ax.grid(alpha=0.3)
    ax.legend()

axs[1].set_xlabel('Año')
plt.suptitle("Regresión lineal de la precipitación anual, ERA5 (1991-2024)")
plt.tight_layout()
plt.show()

# Resumen numérico
tabla_reg = pd.DataFrame({
    nombre: {'Pendiente (mm/año)': r.slope,
             'Ordenada al origen (mm)': r.intercept,
             'Valor p': r.pvalue}
    for nombre, r in regs.items()
})
print(tabla_reg.round(3))

# 8. Conversiones
anuales = {"Región A (noroeste)": anual_A, "Región B (sur)": anual_B}

filas = {}
for nombre, reg in regs.items():
    a = anuales[nombre]
    mm_decada  = reg.slope * 10
    pct_decada = mm_decada / float(a.mean()) * 100
    filas[nombre] = {
        "Pendiente (mm/año)":          reg.slope,
        "Tendencia (mm/década)":       mm_decada,
        "Promedio anual (mm/año)":     float(a.mean()),
        "Tendencia (% por década)":    pct_decada,
        "Valor p":                     reg.pvalue,
    }

tabla_tend = pd.DataFrame(filas).round(3)
print(tabla_tend)

fig, ax = plt.subplots(figsize=(8, 2.8))
ax.axis('off')
t = ax.table(cellText=tabla_tend.map(lambda v: f'{v:.3f}').values,
             rowLabels=tabla_tend.index, colLabels=tabla_tend.columns,
             loc='center', cellLoc='center')
t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1, 1.6)
t.auto_set_column_width([-1, 0, 1])
plt.show()

# 11. Mann-Kendall y pendiente de Sen

resultados = {}

for nombre, a in anuales.items():
    x = a['year'].values
    y = a.values

    mk  = stats.kendalltau(x, y)
    sen = stats.theilslopes(y, x)

    resultados[nombre] = {
        'Mann-Kendall tau':            mk.statistic,
        'Mann-Kendall valor p':        mk.pvalue,
        'Pendiente de Sen (mm/año)':   sen.slope,
        'Sen (mm/década)':             sen.slope * 10,
        'Sen (% por década)':          sen.slope * 10 / float(a.mean()) * 100,
        'IC 95% Sen inferior (mm/año)': sen.low_slope,
        'IC 95% Sen superior (mm/año)': sen.high_slope,
    }

tabla_mk = pd.DataFrame(resultados)
print(tabla_mk.round(3))

# Comparación con la regresión lineal, para la pregunta 12
comparacion = pd.DataFrame({
    nombre: {
        'Pendiente lineal (mm/año)':  regs[nombre].slope,
        'Pendiente de Sen (mm/año)':  resultados[nombre]['Pendiente de Sen (mm/año)'],
        'Valor p regresión':          regs[nombre].pvalue,
        'Valor p Mann-Kendall':       resultados[nombre]['Mann-Kendall valor p'],
    }
    for nombre in anuales
})
print(comparacion.round(3))

# Gráfica de comparación
fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

for ax, (nombre, a), color in zip(axs, anuales.items(), ['firebrick', 'navy']):
    x = a['year'].values
    y = a.values
    sen = stats.theilslopes(y, x)

    ax.plot(x, y, color=color, marker='o', linewidth=1.2, label='Serie anual')
    ax.plot(x, regs[nombre].intercept + regs[nombre].slope * x,
            color='black', linestyle='--', linewidth=2, label='Regresión lineal')
    ax.plot(x, sen.intercept + sen.slope * x,
            color='gold', linestyle='-', linewidth=2, label='Recta de Sen')
    ax.set_title(nombre)
    ax.set_ylabel('Precipitación (mm/año)')
    ax.grid(alpha=0.3)
    ax.legend()

axs[1].set_xlabel('Año')
plt.suptitle('Regresión lineal y pendiente de Sen, ERA5 (1991-2024)')
plt.tight_layout()
plt.show()