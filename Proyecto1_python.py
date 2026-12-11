# PROYECTO 1

import pandas as pd
import xarray as xr
from pathlib import Path
import os
import matplotlib.pyplot as plt
import numpy as np

RUTA = Path.home() / "Downloads"

VARIABLES = ["O3", "NO2", "TMP", "HR", "VV"]

ESTACIONES = {
    "Carrillo Puerto":     "408_Carrillo_Puerto",
    "Corregidora":         "450_Corregidora",
    "Epigmenio González":  "460_Epigmenio_Gonzalez",
    "Félix Osores":        "169_Felix_Osores",
    "Josefa Vergara":      "454_Josefa_Vergara",
}

# a)

def leer_variable(carpeta, var, ruta=RUTA):
    """Lee un CSV y devuelve un DataFrame con índice datetime."""
    archivo = Path(ruta) / carpeta / f"{var}.csv"
    if not archivo.exists():
        return None
    # keep_default_na=False para que la bandera "NULL" y las vacías se conservan como texto
    d = pd.read_csv(archivo, keep_default_na=False, dtype={"bandO": str})
    d["fecha_hora"] = pd.to_datetime(d["fecha"]) + pd.to_timedelta(d["hora"], unit="h")
    d = d.set_index("fecha_hora").sort_index()
    return d[["valor", "bandO"]]

def tabla_horaria(carpeta, ruta=RUTA):
    """Devuelve una columna por variable, índice horario completo."""
    vals, bands = {}, {}
    for v in VARIABLES:
        d = leer_variable(carpeta, v, ruta)
        if d is None:
            print(f"  aviso: no existe {Path(ruta) / carpeta / (v + '.csv')}")
            continue
        vals[v] = d["valor"]
        bands[v] = d["bandO"]
    if not vals:
        raise FileNotFoundError(
            f"No se encontró ningún CSV en {Path(ruta) / carpeta}. "
            "Revisa RUTA y el nombre de la carpeta."
        )
    valores = pd.DataFrame(vals)
    banderas = pd.DataFrame(bands)
    # Índice horario continuo
    idx = pd.date_range(valores.index.min().floor("D"), valores.index.max(), freq="h")
    valores = valores.reindex(idx)
    banderas = banderas.reindex(idx)
    valores.index.name = banderas.index.name = "fecha_hora"
    return valores, banderas

def cargar_todo(ruta=RUTA):
    """Carga las cinco estaciones"""
    valores, banderas = {}, {}
    for nombre, carpeta in ESTACIONES.items():
        valores[nombre], banderas[nombre] = tabla_horaria(carpeta, ruta)
    return valores, banderas

def resumen(valores):
    """Inicio, fin, número de horas y registros presentes por variable."""
    filas = {}
    for nombre, df in valores.items():
        fila = {"inicio": df.index.min(), "fin": df.index.max(), "horas_indice": len(df)}
        fila.update({f"n_{c}": int(df[c].notna().sum()) for c in df.columns})
        filas[nombre] = fila
    return pd.DataFrame(filas).T

# d)

VENTANA = (pd.Timestamp("2021-07-01 00:00"), pd.Timestamp("2026-10-31 23:00"))
RELLENOS = (-9999, -9.999)

def mascara_valida(valores, banderas):
    """Un dato es válido si:
      - la hora existe en el archivo (no es NaN),
      - su bandera es VA,
      - no es un valor de relleno (-9999 o -9.999),
      - no es físicamente imposible de forma evidente:
        negativo, HR > 100 %.
    """
    ok = (banderas == "VA") & valores.notna() & ~valores.isin(RELLENOS) & (valores >= 0)
    for c in ("O3", "NO2"):
        if c in valores:
            ok[c] &= valores[c] < 1
    if "HR" in valores:
        ok["HR"] &= valores["HR"] <= 100
    return ok

def tabla_disponibilidad(valores, banderas, ventana=VENTANA):
    """Tabla con periodo y porcentaje de datos válidos.

    Columnas:
      inicio, fin - primer y último dato válido en todo el archivo
      horas_validas - total de horas válidas en todo el archivo
      pct_periodo_propio - % válido entre su primer y último dato válido
      horas_validas_ventana - horas válidas dentro de la ventana del proyecto
      pct_ventana - % válido sobre TODAS las horas de la ventana
    """
    n_ventana = len(pd.date_range(*ventana, freq="h"))
    filas = []
    for est in valores:
        ok = mascara_valida(valores[est], banderas[est])
        for var in ok.columns:
            s = ok[var]
            n = int(s.sum())
            if n == 0:
                filas.append((est, var, pd.NaT, pd.NaT, 0, 0.0, 0, 0.0))
                continue
            ini, fin = s.index[s][0], s.index[s][-1]
            n_propio = int((fin - ini) / pd.Timedelta("1h")) + 1
            n_vent = int(s.loc[ventana[0]:ventana[1]].sum())
            filas.append((est, var, ini, fin, n, 100 * n / n_propio,
                          n_vent, 100 * n_vent / n_ventana))
    cols = ["estacion", "variable", "inicio", "fin", "horas_validas",
            "pct_periodo_propio", "horas_validas_ventana", "pct_ventana"]
    return pd.DataFrame(filas, columns=cols).set_index(["estacion", "variable"])

# e)

def disponibilidad_diaria(valores, banderas, var):
    """DataFrame con la fracción de horas válidas en cada día:
    0 = ninguna hora válida, 1 = las 24 horas válidas."""
    cols = {}
    for est in valores:
        ok = mascara_valida(valores[est], banderas[est])[var]
        cols[est] = ok.resample("D").sum() / 24
    return pd.DataFrame(cols)

def matriz_anio_dia(serie_diaria, ventana=VENTANA):
    """Serie diaria en froma de matriz año x día del año.
    Los días fuera de la ventana quedan como NaN.
    """
    s = serie_diaria.copy()
    s = s[(s.index >= ventana[0].normalize()) & (s.index <= ventana[1].normalize())]
    anios = range(ventana[0].year, ventana[1].year + 1)
    mat = pd.DataFrame(np.nan, index=list(anios), columns=range(1, 367))
    col = pd.to_datetime({"year": 2000, "month": s.index.month, "day": s.index.day}).dt.dayofyear
    for fecha, c, v in zip(s.index, col, s.values):
        mat.at[fecha.year, c] = v
    return mat

def mapa_calor_disponibilidad(valores, banderas, var, ventana=VENTANA):
    """Figura con mapa de calor por estación y una sola barra
    de colores a la derecha."""
    disp = disponibilidad_diaria(valores, banderas, var)
    estaciones = list(valores)
    n = len(estaciones)

    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#d9d9d9") # gris = fuera de la ventana del proyecto

    fig, axes = plt.subplots(n, 1, figsize=(11, 1.75 * n + 1.2), sharex=True,
                             constrained_layout=True)
    for ax, est in zip(axes, estaciones):
        mat = matriz_anio_dia(disp[est], ventana)
        im = ax.imshow(np.ma.masked_invalid(mat.values), aspect="auto", cmap=cmap,
                       vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(len(mat.index)))
        ax.set_yticklabels(mat.index, fontsize=8)
        ax.set_title(est, loc="left", fontsize=10, fontweight="bold")

    # eje x: inicio de cada mes
    inicios = [pd.Timestamp(2000, m, 1).dayofyear - 1 for m in range(1, 13)]
    nombres = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    axes[-1].set_xticks(inicios)
    axes[-1].set_xticklabels(nombres, fontsize=8)
    axes[-1].set_xlabel("Día del año (marcas = primer día de cada mes)")

    cb = fig.colorbar(im, ax=axes, location="right", shrink=0.9, pad=0.02, aspect=40)
    cb.set_label("Fracción de horas válidas del día")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cb.set_ticklabels(["0 (sin datos)", "0.25", "0.50", "0.75 (18 h, norma)", "1 (24 h)"])
    cb.ax.axhline(0.75, color="white", lw=1.2)
    fig.suptitle(f"Disponibilidad diaria de {var} (gris: fuera de jul 2021 - oct 2026)",
                 fontsize=12)
    return fig

# f) Limpieza

LIMITES = {
    "conc_max": 1.0,    # O3 o NO2 > 1 ppm es físicamente imposible
    "hr_max": 100,    # %
    "tmp_min": -10,    # °C
    "tmp_max": 45,     # °C
    "vv_max": 20,     # m/s
    "racha_ceros": 6,      # h consecutivas de ceros exactos en O3 o NO2
    "base_no2": 0.10,   # 24 h seguidas con NO2 >= este valor
    "salto": 0.10,   # pico aislado (sube y baja más que esto en 1 h)
    "conc_sospechosa": 0.20,   # O3 o NO2 por encima de esto = revisar
    "vv_sospechoso": 13,     # m/s: por encima del máximo de las demás estaciones
}
MIN_HORAS_DIA = 18

# Se exlcuyen de acuerdo a lo argumentado en los incisos anteriores
VARIABLES_EXCLUIDAS = {"Carrillo Puerto": ["TMP", "HR", "VV"]}

def _rachas_de_ceros(x, minimo):
    z = (x == 0)
    grupo = (~z).cumsum()
    largo = z.groupby(grupo).transform("sum")
    return z & (largo >= minimo)

def limpiar(valores, banderas, lim=LIMITES):
    """Aplica los criterios de limpieza. Devuelve (limpio, sospechoso, resumen).

    limpio      {estación: DataFrame}  valores horarios; NaN donde se eliminó un dato
    sospechoso  {estación: DataFrame}  máscaras booleanas de datos SOSPECHOSOS que se conservan
    resumen     DataFrame (estación, variable) con el conteo de datos eliminados por criterio

    """
    limpio, sospechoso, filas = {}, {}, []
    for est, v in valores.items():
        b = banderas[est]
        x = v.copy()
        orig = v.notna().sum()
        conteo = {}

        def quitar(mascara, criterio):
            nonlocal x
            m = mascara & x.notna()
            conteo[criterio] = m.sum()
            x = x.mask(m)

        vacio = pd.DataFrame(False, index=v.index, columns=v.columns)

        quitar((b != "VA") | v.isin(RELLENOS), "bandera_o_relleno")
        quitar(v < 0, "negativo")

        m = vacio.copy()
        for c in ("O3", "NO2"):
            if c in m: m[c] = v[c] >= lim["conc_max"]
        if "HR" in m:  m["HR"] = v["HR"] > lim["hr_max"]
        if "TMP" in m: m["TMP"] = (v["TMP"] < lim["tmp_min"]) | (v["TMP"] > lim["tmp_max"])
        if "VV" in m:  m["VV"] = v["VV"] > lim["vv_max"]
        quitar(m, "fuera_de_rango")

        m = vacio.copy()
        if "HR" in v:
            hr0 = (v["HR"] == 0)
            for c in ("TMP", "HR", "VV"):
                if c in m: m[c] = hr0
        quitar(m, "ceros_falsos_meteo")

        m = vacio.copy()
        simult = (x["O3"] == 0) & (x["NO2"] == 0)
        m["O3"], m["NO2"] = simult, simult
        quitar(m, "ceros_simultaneos")

        m = vacio.copy()
        for c in ("O3", "NO2"):
            m[c] = _rachas_de_ceros(x[c], lim["racha_ceros"])
        quitar(m, "racha_ceros")

        m = vacio.copy()
        q = x["NO2"].rolling(24).min() >= lim["base_no2"]
        m["NO2"] = q[::-1].rolling(24, min_periods=1).max()[::-1] > 0
        quitar(m, "base_no2_anomala")

        m = vacio.copy()
        for c in VARIABLES_EXCLUIDAS.get(est, []):
            m[c] = True
        quitar(m, "variable_excluida")

        # marcar sospechosos (no se eliminan)
        sos = {}
        for c in ("O3", "NO2"):
            d1, d2 = x[c] - x[c].shift(1), x[c] - x[c].shift(-1)
            sos[c, "pico_aislado"] = ((d1 > lim["salto"]) & (d2 > lim["salto"])) | \
                                     ((d1 < -lim["salto"]) & (d2 < -lim["salto"]))
            sos[c, "extremo"] = x[c] > lim["conc_sospechosa"]
        sos["VV", "viento_alto"] = x["VV"] > lim["vv_sospechoso"]
        s_df = pd.DataFrame(sos)
        s_df.columns = pd.MultiIndex.from_tuples(s_df.columns, names=["variable", "criterio"])

        limpio[est], sospechoso[est] = x, s_df

        for var in v.columns:
            fila = {"estacion": est, "variable": var, "datos_originales": int(v[var].notna().sum())}
            for crit, serie in conteo.items():
                fila[crit] = int(serie[var])
            fila["datos_limpios"] = int(x[var].notna().sum())
            for (vv, crit) in s_df.columns:
                if vv == var:
                    fila[f"sosp_{crit}"] = int(s_df[vv, crit].sum())
            filas.append(fila)
    resumen_ = pd.DataFrame(filas).set_index(["estacion", "variable"]).fillna(0).astype(int)
    return limpio, sospechoso, resumen_

def medias_diarias(limpio, min_horas=MIN_HORAS_DIA):
    """Promedios diarios válidos. Devuelve (medias, horas)"""
    medias, horas = {}, {}
    for est, x in limpio.items():
        r = x.resample("D")
        n = r.count()
        medias[est] = r.mean().where(n >= min_horas)
        horas[est] = n
    return medias, horas

MIN_PCT_ANIO = 75 # % de días del año con promedio diario válido
MIN_PCT_TRIM = 75

def anios_validos(medias, var, ventana=VENTANA, min_anio=MIN_PCT_ANIO, min_trim=MIN_PCT_TRIM):
    """Cobertura anual de var por estación y año calendario.

    Un año es válido si al menos min_anio % de sus días tienen promedio diario válido
    y cada trimestre tiene al menos min_trim % de días válidos. 

    """
    ini, fin = ventana[0].normalize(), ventana[1].normalize()
    filas = []
    for est, m in medias.items():
        ok = m[var].notna()
        ok = ok[(ok.index >= ini) & (ok.index <= fin)]
        for y in range(ventana[0].year, ventana[1].year + 1):
            dias = pd.date_range(f"{y}-01-01", f"{y}-12-31")
            o = ok.reindex(dias, fill_value=False)
            pct = 100 * o.mean()
            trim = [100 * o[dias.quarter == k].mean() for k in (1, 2, 3, 4)]
            filas.append((est, y, pct, *trim, bool(pct >= min_anio and min(trim) >= min_trim)))
    cols = ["estacion", "anio", "pct_dias", "Q1", "Q2", "Q3", "Q4", "anio_valido"]
    return pd.DataFrame(filas, columns=cols).set_index(["estacion", "anio"])

# g)

def grafica_antes_despues(valores, limpio, sospechoso, var="O3",
                          inicio="2021-04-01", fin="2026-11-30"):
    """Una fila por estación; columna izquierda = datos crudos, derecha = datos limpios."""
    estaciones = list(valores)
    n = len(estaciones)
    ymax = max(limpio[e][var].max() for e in estaciones) * 1.1
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.1 * n + 1.2), sharex=True,
                             constrained_layout=True)
    for fila, est in zip(axes, estaciones):
        crudo = valores[est][var][inicio:fin]
        limp = limpio[est][var][inicio:fin]
        axa, axd = fila

        # ---- antes ----
        axa.plot(crudo.index, crudo.values, lw=0.4, color="0.45")
        quitado = crudo.notna() & limp.isna()
        axa.scatter(crudo.index[quitado], crudo[quitado], s=7, color="red", zorder=3,
                    label=f"eliminados ({int(quitado.sum())})")
        axa.set_yscale("symlog", linthresh=0.1, linscale=0.8)
        axa.set_ylim(-15, 80)
        axa.set_yticks([-10, -1, 0, 0.1, 1, 10, 50])
        axa.set_yticklabels(["-10", "-1", "0", "0.1", "1", "10", "50"], fontsize=8)
        axa.set_title(f"{est} - antes", loc="left", fontsize=10, fontweight="bold")
        axa.legend(loc="upper right", fontsize=8, frameon=False)

        # ---- después ----
        axd.plot(limp.index, limp.values, lw=0.4, color="tab:blue")
        sos = sospechoso[est]
        marca = (sos[var, "extremo"] | sos[var, "pico_aislado"])[inicio:fin]
        axd.scatter(limp.index[marca], limp[marca], s=14, color="darkorange", zorder=3,
                    label=f"sospechosos conservados ({int(marca.sum())})")
        axd.set_ylim(0, ymax)
        axd.set_title(f"{est} - después", loc="left", fontsize=10, fontweight="bold")
        axd.tick_params(axis="y", labelsize=8)
        axd.legend(loc="upper right", fontsize=8, frameon=False)

    for ax in axes[-1]:
        ax.tick_params(axis="x", labelsize=8)
    axes[0][0].set_ylabel(f"{var} (ppm), escala simlog", fontsize=8)
    axes[0][1].set_ylabel(f"{var} (ppm), escala lineal", fontsize=8)
    fig.suptitle(f"Serie horaria de {var}: antes y después de la limpieza", fontsize=12)
    return fig

# h)

UMBRAL_PICO = 0.15 # horas de O3 por encima de este valor se revisan
RAZON_CONFIRMA = 0.5 # otra estación debe alcanzar >= 50 % del pico (en la hora +-1 h)


def _o3_y_otras(limpio, var="O3"):
    """DataFrame O3 y, para cada estación, el máximo de las
    otras estaciones en una ventana de +-1 hora."""
    O3 = pd.DataFrame({e: limpio[e][var] for e in limpio})
    R = O3.rolling(3, center=True, min_periods=1).max()
    otras = pd.DataFrame({e: R.drop(columns=e).max(axis=1) for e in O3.columns})
    return O3, otras

def eventos_pico_O3(limpio, umbral=UMBRAL_PICO, separacion="72h", razon=RAZON_CONFIRMA):
    """Agrupa las horas de O3 >= umbral en eventos y evalúa cada uno."""
    O3, otras = _o3_y_otras(limpio)
    alto = O3.stack()
    alto = alto[alto >= umbral].reset_index()
    alto.columns = ["t", "est", "v"]
    alto = alto.sort_values("t")
    evento = (alto["t"].diff() > pd.Timedelta(separacion)).cumsum()
    filas = []
    for _, g in alto.groupby(evento):
        r = g.loc[g["v"].idxmax()]
        est, t, pico = r["est"], r["t"], r["v"]
        otras_max = otras.loc[t, est]
        x = O3[est]
        ancho, h = 1, 1
        while x.get(t + pd.Timedelta(hours=h), np.nan) >= 0.5 * pico: ancho += 1; h += 1
        h = 1
        while x.get(t - pd.Timedelta(hours=h), np.nan) >= 0.5 * pico: ancho += 1; h += 1
        filas.append(dict(estacion=est, fecha_hora=t, pico_ppm=pico, hora=t.hour,
                          max_otras_ppm=otras_max,
                          razon_otras_pico=otras_max / pico if pd.notna(otras_max) else np.nan,
                          ancho_h=ancho, diurno=10 <= t.hour <= 17,
                          horas_sobre_umbral=len(g)))
    ev = pd.DataFrame(filas)
    ev.index = ev.index + 1
    ev.index.name = "evento"
    ev["decision"] = np.where(ev["razon_otras_pico"] >= razon, "real", "error")
    return ev

def descartar_picos_erroneos(limpio, umbral=UMBRAL_PICO, razon=RAZON_CONFIRMA):
    """Elimina (NaN) las horas de O3 >= umbral que ninguna otra estación corrobora
    (otras < razon x valor), más 1 hora a cada lado (transitorios del instrumento).
    Devuelve (limpio_nuevo, n_eliminadas_por_estacion)."""
    O3, otras = _o3_y_otras(limpio)
    nuevo, n = {}, {}
    for est in limpio:
        m = (O3[est] >= umbral) & (otras[est] < razon * O3[est])
        m = m | m.shift(1, fill_value=False) | m.shift(-1, fill_value=False)
        x = limpio[est].copy()
        n[est] = int((m & x["O3"].notna()).sum())
        x.loc[m, "O3"] = np.nan
        nuevo[est] = x
    return nuevo, n

_MESES = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]

def graficar_eventos_pico(limpio, eventos, dias=3):
    """Un panel por evento. O3 de las cinco estaciones en una ventana de +-días
    alrededor del pico (línea vertical punteada). La estación del pico va en línea gruesa."""
    colores = dict(zip(limpio, plt.get_cmap("tab10").colors))
    n = len(eventos)
    filas = (n + 2) // 2 + (0 if (n + 1) % 2 else 0)
    filas = int(np.ceil((n + 1) / 2))
    fig, axes = plt.subplots(filas, 2, figsize=(14, 2.9 * filas + 0.6), constrained_layout=True)
    axes = axes.ravel()
    ymax = max(limpio[e]["O3"].max() for e in limpio) * 1.08
    for ax, (k, ev) in zip(axes, eventos.iterrows()):
        t = ev["fecha_hora"]
        w = slice(t - pd.Timedelta(days=dias), t + pd.Timedelta(days=dias))
        for est in limpio:
            x = limpio[est]["O3"][w]
            es_pico = est == ev["estacion"]
            ax.plot(x.index, x.values, color=colores[est], lw=1.7 if es_pico else 0.9,
                    alpha=1 if es_pico else 0.8, zorder=3 if es_pico else 2,
                    label=est)
        ax.axvline(t, color="k", ls=":", lw=0.9)
        ax.set_ylim(0, ymax)
        ax.set_xlim(t - pd.Timedelta(days=dias), t + pd.Timedelta(days=dias))
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%d-%m"))
        fecha = f"{t.day}-{_MESES[t.month-1]}-{t.year} {t.hour} h"
        ax.set_title(f"Evento {k}: {ev['estacion']}, {fecha}\n"
                     f"pico {ev['pico_ppm']:.3f} ppm | otras/pico = {ev['razon_otras_pico']:.2f} "
                     f"| {ev['ancho_h']} h | -> {ev['decision'].upper()}",
                     loc="left", fontsize=9)
        ax.set_ylabel("O3 (ppm)", fontsize=8)
    # panel sobrante: leyenda
    for ax in axes[n:]:
        ax.axis("off")
    h = [plt.Line2D([0], [0], color=c, lw=2) for c in colores.values()]
    axes[n].legend(h, list(colores), loc="center", fontsize=10, title="Estación")
    fig.suptitle("Picos altos de O3 en las cinco estaciones (ventana de +-3 días)", fontsize=12)
    return fig

# i) - m)
ANIOS_VALIDOS = (2023, 2024, 2025)      # años válidos para O3 y NO2 (ver anios_validos)
MESES_LLUVIA = (6, 7, 8, 9)             # jun-sep


def va_invalidos(res_limpieza, picos_descartados=None):
    """(i) Datos con bandera VA que la limpieza invalida, por estación y variable."""
    r = res_limpieza
    t = pd.DataFrame({"VA_total": r["datos_originales"] - r["bandera_o_relleno"]})
    t["VA_invalidos"] = r[["negativo", "fuera_de_rango", "ceros_falsos_meteo", "ceros_simultaneos",
                           "racha_ceros", "base_no2_anomala", "variable_excluida"]].sum(axis=1)
    t["pct_invalidos"] = 100 * t["VA_invalidos"] / t["VA_total"]
    if picos_descartados is not None:
        t["picos_O3_descartados"] = [picos_descartados.get(e, 0) if v == "O3" else 0
                                     for e, v in t.index]
    return t


def faltantes_por_hora(valores, banderas, var="O3", ventana=VENTANA):
    """(j) % de las horas de la ventana SIN dato válido, para cada hora del día y estación."""
    cols = {}
    for e in valores:
        ok = mascara_valida(valores[e], banderas[e])[var][ventana[0]:ventana[1]]
        cols[e] = 100 * (1 - ok.groupby(ok.index.hour).mean())
    return pd.DataFrame(cols).rename_axis("hora")


def faltantes_en_dias_parciales(limpio, var="O3", ventana=VENTANA, rango=(6, 17)):
    """(j) En los días con pocas horas válidas (6 a 17), % de esos días en que falta cada hora."""
    cols = {}
    for e in limpio:
        x = limpio[e][var][ventana[0]:ventana[1]]
        n = x.groupby(x.index.date).transform("count")
        xx = x[(n >= rango[0]) & (n <= rango[1])]
        cols[e] = 100 * xx.isna().groupby(xx.index.hour).mean()
    return pd.DataFrame(cols).rename_axis("hora")


def sesgo_horas_faltantes(limpio, var="O3", ventana=VENTANA):
    """(j) Sesgo (%) del promedio diario si se quitan ciertas horas a días COMPLETOS (24 h)."""
    esc = {"faltan 2-5 h": range(2, 6),
           "faltan 0-5 h": range(0, 6),
           "faltan 20-5 h (noche)": list(range(20, 24)) + list(range(0, 6)),
           "faltan 10-17 h (día)": range(10, 18)}
    filas = {}
    for e in limpio:
        x = limpio[e][var][ventana[0]:ventana[1]]
        n = x.groupby(x.index.date).transform("count")
        xx = x[n == 24]
        dia = pd.Index(xx.index.date)
        completo = xx.groupby(dia).mean()
        fila = {"dias_completos": int(completo.size), "media_ppb": 1000 * completo.mean()}
        for nombre, hs in esc.items():
            y = xx[~xx.index.hour.isin(list(hs))]
            m = y.groupby(pd.Index(y.index.date)).mean()
            fila[nombre + " (%)"] = 100 * (m - completo).mean() / completo.mean()
        filas[e] = fila
    return pd.DataFrame(filas).T


def ciclo_mensual(medias, var="O3", anios=ANIOS_VALIDOS):
    """(k) Media mensual (ppb) de los promedios diarios válidos en los años válidos."""
    cols = {}
    for e, m in medias.items():
        s = m[var][m[var].index.year.isin(anios)].dropna() * 1000
        cols[e] = s.groupby(s.index.month).mean()
    t = pd.DataFrame(cols).rename_axis("mes")
    t["promedio"] = t.mean(axis=1)
    return t


def sesgo_meses_faltantes(medias, var="O3", anios=ANIOS_VALIDOS, meses=MESES_LLUVIA):
    """(k) Cuánto cambia la media anual (ppb) si faltan los `meses` (por defecto jun-sep)."""
    filas = {}
    for e, m in medias.items():
        s = m[var][m[var].index.year.isin(anios)].dropna() * 1000
        sin = s[~s.index.month.isin(meses)].mean()
        filas[e] = {"media_anual": s.mean(), "media_sin_meses": sin,
                    "media_en_esos_meses": s[s.index.month.isin(meses)].mean(),
                    "sesgo_ppb": sin - s.mean(), "sesgo_pct": 100 * (sin - s.mean()) / s.mean()}
    return pd.DataFrame(filas).T


def sesgo_anio_parcial(medias, anio=2022, var="O3", anios_ref=ANIOS_VALIDOS):
    """(k) Si solo se conocen los días disponibles de `anio`, ¿cuánto se sesga la media anual?
    Se compara, en los años de referencia, la media de esos mismos días del calendario con
    la media del año completo."""
    filas = {}
    for e, m in medias.items():
        s = m[var]
        d = s[str(anio)].dropna()
        dias = set(zip(d.index.month, d.index.day))
        ref = s[s.index.year.isin(anios_ref)].dropna() * 1000
        usa = [(a, b) in dias for a, b in zip(ref.index.month, ref.index.day)]
        filas[e] = {"dias_disponibles": len(d), "meses": sorted(set(d.index.month)),
                    "ref_mismos_dias": ref[usa].mean(), "ref_anio_completo": ref.mean(),
                    "sesgo_ppb": ref[usa].mean() - ref.mean(),
                    "sesgo_pct": 100 * (ref[usa].mean() - ref.mean()) / ref.mean()}
    return pd.DataFrame(filas).T


def comparar_estaciones(medias, anios=ANIOS_VALIDOS):
    """(m) Media (ppb) de O3 y NO2 por estación en los años válidos."""
    filas = {}
    for e, m in medias.items():
        filas[e] = {v: 1000 * m[v][m[v].index.year.isin(anios)].mean() for v in ("O3", "NO2")}
    return pd.DataFrame(filas).T


def estaciones_por_dia(medias, var="O3", ventana=VENTANA):
    """(m) Número de días de la ventana con 0, 1, ..., 5 estaciones con promedio diario válido."""
    d = pd.DataFrame({e: m[var] for e, m in medias.items()})[ventana[0]:ventana[1]]
    return d.notna().sum(axis=1).value_counts().sort_index().rename("dias")


def correlacion_entre_estaciones(medias, var="O3", anios=ANIOS_VALIDOS):
    """(m) Correlación de Pearson entre los promedios diarios de las estaciones."""
    d = pd.DataFrame({e: m[var] for e, m in medias.items()})
    return d[d.index.year.isin(anios)].corr()

# PARTE 2

DIAS_SEMANA = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]

def _colores(estaciones):
    return dict(zip(estaciones, plt.get_cmap("tab10").colors))


def _multi(cols):
    df = pd.DataFrame(cols)
    df.columns = pd.MultiIndex.from_tuples(df.columns, names=["estacion", "variable"])
    return df


def ciclo_diario(limpio, anios=ANIOS_VALIDOS):
    """2(a)-(b) Promedio horario (ppb) por hora del día y estación.
    Variables: O3, NO2, Ox = O3 + NO2 (solo horas con ambos datos) y O3_par = O3 en esas
    mismas horas, para comparar O3 y Ox con exactamente la misma muestra."""
    cols = {}
    for e, x in limpio.items():
        d = x[x.index.year.isin(anios)]
        ox = d["O3"] + d["NO2"]
        t = pd.DataFrame({"O3": d["O3"], "NO2": d["NO2"], "Ox": ox,
                          "O3_par": d["O3"].where(ox.notna())})
        g = t.groupby(t.index.hour).mean() * 1000
        for v in g:
            cols[(e, v)] = g[v]
    out = _multi(cols)
    out.index.name = "hora"
    return out


def ciclo_semanal(medias, anios=ANIOS_VALIDOS):
    """2(c) Promedio (ppb) de los promedios diarios válidos por día de la semana (0 = lunes)."""
    cols = {}
    for e, m in medias.items():
        mm = m[m.index.year.isin(anios)] * 1000
        for v in ("O3", "NO2"):
            s_ = mm[v].dropna()
            cols[(e, v)] = s_.groupby(s_.index.dayofweek).mean()
    out = _multi(cols)
    out.index = DIAS_SEMANA
    return out


def ciclo_anual(medias, anios=ANIOS_VALIDOS):
    """2(d) Promedio mensual (ppb) usando solo días válidos (>= 18 h)."""
    cols = {}
    for e, m in medias.items():
        mm = m[m.index.year.isin(anios)] * 1000
        for v in ("O3", "NO2"):
            s_ = mm[v].dropna()
            cols[(e, v)] = s_.groupby(s_.index.month).mean()
    out = _multi(cols)
    out.index.name = "mes"
    return out


def _panel_estaciones(estaciones, titulo, figsize=(13, 7.5)):
    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True, sharey=True,
                             constrained_layout=True)
    fig.suptitle(titulo, fontsize=12)
    return fig, axes.ravel()


def graficar_ciclo_diario(cd):
    """2(a) O3 y NO2 juntos, un panel por estación."""
    est = list(cd.columns.get_level_values(0).unique())
    fig, axes = _panel_estaciones(est, "Ciclo diario de O3 y NO2 (promedio horario, 2023-2025)")
    for ax, e in zip(axes, est):
        ax.plot(cd.index, cd[(e, "O3")], color="tab:blue", lw=2, marker="o", ms=3, label="O3")
        ax.plot(cd.index, cd[(e, "NO2")], color="tab:orange", lw=2, marker="s", ms=3, label="NO2")
        ax.set_title(e, loc="left", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.set_xticks(range(0, 24, 3))
    for ax in axes[3:]:
        ax.set_xlabel("Hora del día")
    for ax in axes[::3]:
        ax.set_ylabel("Concentración (ppb)")
    axes[-1].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc="center", fontsize=11, title="Contaminante")
    return fig


def graficar_ox(cd):
    """2(b) Ox = O3 + NO2 junto con O3 (misma muestra horaria), un panel por estación."""
    est = list(cd.columns.get_level_values(0).unique())
    fig, axes = _panel_estaciones(est, "Ciclo diario de O3 y de Ox = O3 + NO2 (2023-2025)")
    for ax, e in zip(axes, est):
        ax.plot(cd.index, cd[(e, "O3_par")], color="tab:blue", lw=2, marker="o", ms=3, label="O3")
        ax.plot(cd.index, cd[(e, "Ox")], color="k", lw=2, ls="--", marker="^", ms=3, label="Ox")
        ax.fill_between(cd.index, cd[(e, "O3_par")], cd[(e, "Ox")], color="tab:orange",
                        alpha=0.25, label="NO2 (diferencia)")
        ax.set_title(e, loc="left", fontsize=10, fontweight="bold")
        ax.grid(alpha=0.3)
        ax.set_xticks(range(0, 24, 3))
    for ax in axes[3:]:
        ax.set_xlabel("Hora del día")
    for ax in axes[::3]:
        ax.set_ylabel("Concentración (ppb)")
    axes[-1].axis("off")
    h, l = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, l, loc="center", fontsize=11)
    return fig


def _dos_paneles(tabla, titulo, xlabel, xticks=None, xticklabels=None, fin_de_semana=False):
    est = list(tabla.columns.get_level_values(0).unique())
    col = _colores(est)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    for ax, v in zip(axes, ("O3", "NO2")):
        x = np.arange(len(tabla.index))
        for e in est:
            ax.plot(x, tabla[(e, v)].values, color=col[e], lw=2, marker="o", ms=4, label=e)
        if fin_de_semana:
            ax.axvspan(4.5, 6.5, color="0.9", zorder=0)
        ax.set_xticks(x if xticks is None else xticks)
        ax.set_xticklabels(list(tabla.index) if xticklabels is None else xticklabels)
        ax.set_title(v, loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Concentración (ppb)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(titulo, fontsize=12)
    return fig


def graficar_ciclo_semanal(cs):
    """2(c) Ciclo semanal de O3 y NO2 (sombreado: fin de semana)."""
    return _dos_paneles(cs, "Ciclo semanal (promedios diarios válidos, 2023-2025)",
                        "Día de la semana", fin_de_semana=True)


def graficar_ciclo_anual(ca):
    """2(d) Ciclo anual de O3 y NO2 (solo días válidos)."""
    return _dos_paneles(ca, "Ciclo anual (promedios diarios válidos, 2023-2025)", "Mes",
                        xticklabels=_MESES)


if __name__ == "__main__":
    valores, banderas = cargar_todo()

    # Parte 1(a) y 1(d): tablas
    print(resumen(valores).to_string())
    print(tabla_disponibilidad(valores, banderas).round(1).to_string())

    # Parte 1(e): mapas de calor de disponibilidad diaria
    mapa_calor_disponibilidad(valores, banderas, "O3")
    mapa_calor_disponibilidad(valores, banderas, "NO2")

    # Parte 1(f): limpieza, promedios diarios válidos y años válidos
    limpio, sospechoso, res_limpieza = limpiar(valores, banderas)
    print(res_limpieza.to_string())
    medias, horas = medias_diarias(limpio)
    for var in ("O3", "NO2"):
        print(f"\nAños válidos para {var}:")
        print(anios_validos(medias, var).round(0)["anio_valido"].unstack().to_string())

    # Parte 1(g): serie horaria de O3 antes y después de la limpieza
    grafica_antes_despues(valores, limpio, sospechoso, "O3")

    # Parte 1(h): picos altos de O3, ¿eventos reales o errores?
    eventos = eventos_pico_O3(limpio)
    print(eventos.round(3).to_string())
    graficar_eventos_pico(limpio, eventos)
    # Se descartan los picos que ninguna otra estación corrobora (datos finales para el resto)
    limpio, n_descartadas = descartar_picos_erroneos(limpio)
    print("Horas de O3 descartadas por pico no corroborado:", n_descartadas)
    medias, horas = medias_diarias(limpio)      # promedios diarios con los datos ya depurados                  # (m)

    # Parte 2(a)-(d): ciclos diario, de Ox, semanal y anual (datos depurados, años válidos)
    cd = ciclo_diario(limpio)
    cs = ciclo_semanal(medias)
    ca = ciclo_anual(medias)
    print(cd.round(1).to_string())
    print(cs.round(1).T.to_string())
    print(ca.round(1).T.to_string())
    graficar_ciclo_diario(cd)
    graficar_ox(cd)
    graficar_ciclo_semanal(cs)
    graficar_ciclo_anual(ca)

    plt.show()