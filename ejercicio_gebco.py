# BATIMETRÍA

import xarray as xr
from pathlib import Path

carpeta = Path.home() / "Downloads"
ds_b = xr.open_dataset ( carpeta / "gebco_2026_n28.0_s18.0_w-93.0_e-85.0.nc")
print(ds_b)
print(ds_b.dims)
print(ds_b.sizes)
print(ds_b.coords)
print(ds_b.data_vars)

print("==================================================")

print(ds_b["crs"])
print(ds_b["crs"].attrs)
print(ds_b["crs"].attrs["long_name"])

print("==================================================")

print(ds_b["lon"]) 
print(ds_b["lon"].attrs)

print("==================================================")

print(ds_b["lat"])
print(ds_b["lat"].attrs)

print("==================================================")

elev = (ds_b["elevation"])
print(elev)
print(elev.attrs)
print(elev.values, elev.values[-1])


# 1. DESCRIPCIÓN DE ARCHIVO

# a) Sus variables son "lat" latitutd, "lon" longitud, "elevation" elevación y "crs"
# b) Tiene un tamaño de 18MB con dimensiones de 2400 de latitud y 1920 de longitud
# c) La latitud va de 18°N a 28°N. La longitud va de -93°E a -85°E
# d) Las unidades de la elevación están en metros (m)
# e) La elevación máxima es de 10m y la mínima es de -4848m. Es positiva porque se refiere a los metros SOBRE el nivel del mar,
#    mientras que los valores negativos indican metros BAJO el nivel del mar.
# f) La resolución es de 450m

banco_camp = elev.sel(lat=22.0,lon=-90.5,method="nearest")
print(banco_camp.values)
print(banco_camp.coords)

canal_coz = elev.sel(lat=20.45,lon=-87.0,method="nearest")
print(canal_coz.values)
print(canal_coz.coords)

canal_yuc = elev.sel(lat=21.8,lon=-85.8,method="nearest")
print(canal_yuc.values)
print(canal_yuc.coords)

print("==================================================")

# 2. TRES PUNTOS

# a) Banco de Campeche: 31m de profundidad, Coordenadas Lat 22 | Lon -90
#    Canal de Cozumel: 4m de profundidad, Coordenadas Lat 20.45 | Lon -87.0
#    Canal de Yucatán: 2010m de profundidad, Coordenas Lat 21.8 | Lon -85.8
# b) El más profundo es el Canal de Yucatán
# c) Porque el método "nearest" busca el punto más cercano a las coordenadas dadas, no necesariamente el punto exacto proporcionado

banco_campeche = elev.sel(lat = slice(21.8,23.5), lon = slice(-90.0,-87.5))
print(banco_campeche.values)
print(banco_campeche.coords)
print(banco_camp.mean())

print("==================================================")

# 3. BANCO DE CAMPECHE

# a) La profundidad mayor es de 869m
# b) La profundidad menor es de 24m
# c) La prfundidad promedio es de 31m

total_elev = elev.size
bajo_nivel = elev.where (elev < 0)
puntos_bajo_nivel= bajo_nivel.count()
porcentaje_bajo_nivel = (puntos_bajo_nivel / total_elev) * 100
print(porcentaje_bajo_nivel)

bajo_200 = elev.where (elev < -200)
puntos_bajo_200 = bajo_200.count()
porcentaje_bajo_200 = (puntos_bajo_200 / puntos_bajo_nivel) * 100
print(porcentaje_bajo_200)

print("==================================================")

# 4. TIERRA Y MAR
# a) El porcentaje de puntos bajo el nivel del mar con respecto al total de puntos es de 84.86%
# b) El porcentaje de puntos menores a los 200m de profundidad con respecto a los puntos bajo el nivel del mar es de 76.33%

# 5. MAPA
# a) plot de elev

import matplotlib.pyplot as plt
elev.plot(vmin=-300,vmax=300)
plt.show()

# 6. PERFIL
# a) plot de mar_tierra
# b) La altura máxima en tierra se encuentra en la longitud -89.76 y es de 67m
# c) La profunidad máxima del lado del Golfo es de 1559m mientras que del
#    lado de Caribe la mayor profundidad es de 4571m
# d) Las costas se encuentran en las longitudes aproximadas de -92 del lado del 
#    Golfo y de -87 del lado del Caribe
# e) La plataforma continental es mas ancha del lado del Caribe


mar_tierra = elev.sel (lat = 20.5, method="nearest")
mar_tierra = mar_tierra.sel (lon = slice(-93,-85))
mar_tierra.plot()
plt.show()

print(mar_tierra.values)
print(mar_tierra.max())
print(mar_tierra.idxmax("lon"))
bajo_200_mt = mar_tierra.where(mar_tierra < -200)
bajo_200_mt.plot()
plt.show()