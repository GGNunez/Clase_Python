import pandas as pd
import numpy as np
import seaborn as sns

print("============= Ejercicio 1. Series y DataFrame ==============")

print("1.1 Crear Series")
s1 = pd.Series([1, 2, 3, 4, 5])
s2 = pd.Series([1, 2, 3, 4, 5], index=["a", "b", "c", "d", "e"])
s3 = pd.Series([10, 20, 30, 40, 50])
print(s1)
print(s2)
print(type(s1))

print("a) El tipo de s1 es una clase con el nombre de: pandas.core.series.Series")
print("b) El index que se le asignó a s1 es de 0 a 4")

print ("1.2 Operaciones elemento a elemento")

print("a)")

print(s1*2)
print(s1+5)
print(s1**2)

print("b)")

print(s1+s3)
print(s1*s3)

print("c)")
print(s1*s2)
print("Da una tabla llena de NaN, se debe a a que tiene una indexación diferente")

print("d)")
s4 = pd.Series([1, 2, 3], index=["a", "b", "c"])
s5 = pd.Series([10, 20, 30], index=["b", "c", "d"])
print(s4 + s5)
print("Los valores que no tiene una indexación que coincida dará un NaN al no tener otro elemento para interactuar")

print("1.3 Funciones de numpy sobre Series")

print("a)")
print(np.sqrt(s1))
print(np.exp(s1))
print(np.log(s1))

print("b)")
print("Regresa tablas con valores flotantes y la indexación se mantiene igual que s1")
print(np.sqrt(s2))

print("c)")

print("1.4 Estadística básica")

print("a)") 
print(s1.mean())
print(s1.sum())
print(s1.std())
print(s1.min())
print(s1.max())

print("b)")
print(s1.describe())
print("Regresa varias medidas estadísticas")



print("c)")
print(s1.std())
print(np.std(s1.values))
print("No dan lo mismo. En el caso de pandas muestra la desviación estándar muestral, mientras que numpy arroja la desviación estándar poblacional")

print("1.5 Un primer DataFrame")

df_chico = pd.DataFrame({
"nombre": ["Ana", "Beto", "Carla"],
"edad": [25, 30, 35],
"altura": [1.60, 1.75, 1.68]
})

print("a)")
print(df_chico)
print(df_chico.dtypes)
print(df_chico.index)

print("b)")
edades = df_chico["edad"]
print(edades.dtypes)
print("La columna edad es de valores enteros")

print("c)")
df_renombrado = df_chico.rename(columns={"edad": "anios"})
print(df_renombrado)
print(df_chico)
print("El original no cambió, solo el nuevo data frame renombrado")

print("d)")
df_chico.drop(columns=["altura"])

print("e)")
df_chico.drop(index=1)

print("f)")
df_chico["edad"].astype(float)
print(df_chico.dtypes)

print("============Ejercicio 2. Análisis de dataset tips============")

tips = sns.load_dataset("tips")

print("2.1 Exploración inicial")

print("a)")
print(tips.head())
print(tips.tail())
print(tips.head(10))

print("b)")
print(tips.info)

print("c)")
print(tips.describe())
print("No aparecen las columas de sex, smoker, day, time. Esto es porque no maneja valores numéricos para poder aplicar estadísticos en ellos")

print("d)")
print(tips.shape)
print(tips.columns)
print(tips.index)
print("Tiene 244 filas y 7 columnas")

print("2.2 Selección de columnas")

print("a)")
print(tips["tip"])
print("Es un objeto flotante")

print("b)")
print(tips[["tip"]].dtypes)
print("Es un tipo: object")

print("c)")
print(tips[["tip","total_bill"]])

print("2.3 Selección de filas con loc e iloc")

print("a)")
print(tips.iloc[0])
print(tips.loc[0])
print("Sí son iguales, esto es porque se les está indicando que localicen la misma fila")

print("b)")
tips_ordenado = tips.sort_values("tip", ascending=False)
print(tips_ordenado.head())
print(tips_ordenado.iloc[0])
print(tips_ordenado.loc[0])
print("iloc da la primera fila ordenada de mayor a menor, mientras que loc da la primera fila sin el órden de mayor a menor asignado")

print("c)")
print("iloc selecciona por la indexación que se le indica, mientras que loc selecciona por el nombre de la columna")

print("d)")
print(tips.loc[0:5])
print(tips.iloc[0:5])
print("En el caso de iloc, está dando 5 filas porque se le está indicando la indexación de cada uno de los elementos que quiero que selecciones")
print("Mientras que para loc, da 6 filas porque el nombre de cada fila está asigando por el número del 0 al 5, es decir, 0,1,2,3,4,5")

print("e)")
print(tips_ordenado.loc[0:5])
print("Da un data frame vacío, ya que en este data frame que se ordenó de mayor a menor, no existen filas con los nombres 0,1,2,3,4,5")

print("f)")
print(tips.loc[10,"tip"])
print(tips.iloc[10,1])

print("g)")
print(tips.loc[5:10,"tip"])
print(tips.loc[5:10,"total_bill"])

print(tips.iloc[5:10,[1,0]])
print(tips.iloc[5:11,[1,0]])

print("2.4 Filtros")

print("a)")
mayor_20 = tips["total_bill"] > 20
print(mayor_20)

filtro_tips = tips[mayor_20]
print(filtro_tips)

print("b)")
filtro1_tips = tips[(tips["tip"] > 5) & (tips["day"] == "Sun") & (tips["size"] > 4)]
print (filtro1_tips)

print("c)")
filtro2_tips = tips[(tips["total_bill"] > 30) & (tips["tip"] > 5)]
print(filtro2_tips)
