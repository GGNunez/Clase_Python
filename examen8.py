# Miniexamen 8

import xarray as xr
from pathlib import Path
import matplotlib.pyplot as plt

carpeta = Path.home() / "Downloads"
ds = xr.open_dataset ( carpeta / "gfs_data.nc")
print(ds.data_vars)
print(ds["t"].dims)
print(ds["zh"].dims)

print("="*60)

t_2 = ds["t"].sel(lon=100, lev=2)
t_10 = ds["t"].sel(lon=100, lev=10)
lat = t_10["geolat"]
print(t_10.dims)
z = ds["zh"].sel(lon=100, levp=[10, 11]).mean("lat")
print(z.values)
print(ds["zh"].attrs)

print("="*60)

plt.plot(lat, t_10)
plt.title("Temperatura, nivel 10")
plt.xlabel("Latitud [◦]")
plt.ylabel("Temperatura [K]")
plt.show()

fig, ax = plt.subplots()
ax.plot(lat, t_10)
ax.set_title("Temperatura, nivel 10")
ax.set_xlabel("Latitud [◦]")
ax.set_ylabel("Temperatura [K]")
plt.show()

print("="*60)

fig, ax = plt.subplots()
ax.plot(lat, t_10,
        color="steelblue",
        linestyle="none",
        linewidth=2,
        marker="o",
        markersize=3,
        markevery=10,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth="0.5",
        fillstyle="bottom",
        alpha=0.5,
        label="nivel 10")
ax.set_title("Temperatura, nivel 10")
ax.set_xlabel("Latitud [◦]")
ax.set_ylabel("Temperatura [K]")
plt.show()

