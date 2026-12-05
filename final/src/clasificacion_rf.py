#Este archivo es el test del modelo con random forest
#No entrena nada, no modifica el modelo y no usa las imagenes del train
#recibe el random forest ya entrenado, le aplica las 200 imagenes de test, mide que tan bien le fue y te deja ver cada imagen

import random #Para mezclar las imagenes de test y elegir una al azar
import joblib #carga el modelo de entrenar
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix)

from modelos import entrenar_ml
from src import carga, preprocesamiento, visualizacion


def cargar_modelo():
    #Carga el Random Forest guardado por modelos/entrenar_ml.py. Si todavía no existe, lo entrena
    #(solo con las imágenes de train) y lo guarda.
    #si ya fue entrenado, lo carga
    #no se carga solo el modelo sino un diccionario con el modelo, las caracteristicas y las clases
    
    if not entrenar_ml.RUTA_MODELO.exists():
        print("No hay un modelo guardado: se entrena primero.")
        entrenar_ml.entrenar_modelo()
    return joblib.load(entrenar_ml.RUTA_MODELO) 


def clasificar_test(guardado):
    
    #Test del modelo con las imágenes de test (que el modelo nunca vio al entrenar), mezcladas al azar.
    #Cada imagen se preprocesa con el preprocesamiento del repo, se le extraen las características
    #(la primera vez; después se leen del CSV) y el Random Forest la clasifica.
    #Devuelve un DataFrame en el orden mezclado: numero (1 a N), archivo, clase real, predicción y probabilidades.
    
    #desarma el diccionario en sus tres partes
    modelo, columnas, clases = guardado["modelo"], guardado["caracteristicas"], guardado["clases"]

    #usa la misma funcion que el entrenamiento pero con test
    #la primera vez las calcula en paralelo y las guarda en csv, las proximas veces lee directo del csv
    df = entrenar_ml.tabla_caracteristicas("test") #es importante usar la misma funcion porque el modelo aprendio con las caracteristicas calculadas de una forma, sino no sabria interpretar los numeros

    #Mezcla aleatoria con semilla fija: cada número es siempre la misma imagen (reproducible)
    orden = list(range(len(df)))
    random.Random(entrenar_ml.SEMILLA).shuffle(orden)
    df = df.iloc[orden].reset_index(drop=True)

    #selecciona las 24 caracteristicas en el mismo orden que en el entrenamiento
    #se clasifica las 200 de una vez y devuelve una matriz de 200 x 2, con la probabilidad de clase para cada imagen
    #esa probabilidad es la fraccion de arboles del random forest que votaron por cada clase
    probabilidades = modelo.predict_proba(df[columnas].to_numpy()) 
    resultados = pd.DataFrame({
        "numero": np.arange(1, len(df) + 1),
        "archivo": df["archivo"],
        "real": [clases[e] for e in df["etiqueta"]],
        "prediccion": [clases[i] for i in probabilidades.argmax(axis=1)],
    })

    #tabla de resultados
    for i, clase in enumerate(clases):
        resultados[f"P({clase})"] = probabilidades[:, i]
    resultados["acierto"] = resultados["real"] == resultados["prediccion"]
    return resultados
#se clasifica todo de una vez y se guarda la tabla, asi cuando se elige una imagen no hay que correr todo de nuevo (se muestra exactamente lo que calculo la primer vez)

def mostrar_metricas(resultados, clases):
    #Accuracy de las imágenes de test, reporte por clase y matriz de confusión
    n = len(resultados)
    aciertos = int(resultados["acierto"].sum()) #cuenta los aciertos y calcula accuracy = aciertos/total
    print(f"\nImágenes de test analizadas: {n} (mezcladas al azar)") 
    print(f"Aciertos: {aciertos} de {n}")
    print(f"ACCURACY EN TEST: {accuracy_score(resultados['real'], resultados['prediccion']):.3f}\n")
    
    #Reporte por clase
    print(classification_report(resultados["real"], resultados["prediccion"], labels=clases, digits=3))

    fig, eje = plt.subplots(figsize=(5, 4.5))

    #matriz de confusion para mostrar visualmente los resultados
    ConfusionMatrixDisplay(confusion_matrix(resultados["real"], resultados["prediccion"], labels=clases),
                           display_labels=clases).plot(ax=eje, cmap="Blues", colorbar=False)
    eje.set_title(f"Random Forest en test (accuracy {aciertos / n:.3f})")
    eje.set_xlabel("predicción")
    eje.set_ylabel("clase real")
    fig.tight_layout()
    ruta = entrenar_ml.CARPETA_RESULTADOS / "matriz_confusion_test.png"
    ruta.parent.mkdir(parents=True, exist_ok=True) #crea la carpeta si no existe y guarda la figura 
    fig.savefig(ruta, dpi=110)
    #guarda la tabla completa para las 200 imagenes 
    resultados.to_csv(entrenar_ml.CARPETA_RESULTADOS / "predicciones_test.csv", index=False)
   
    print(f"Matriz de confusión guardada en {ruta}")
    print(f"Predicción de cada imagen guardada en {entrenar_ml.CARPETA_RESULTADOS / 'predicciones_test.csv'}")
    print("(cerrá la ventana de la figura para seguir)")
    plt.show()


def mostrar_imagen(fila, clases):
    #Muestra una de las imágenes de test ya clasificadas: la preprocesada y la salida del modelo.
    ruta = entrenar_ml.CARPETA_DATOS / fila["archivo"] #se toma la imagen de la tabla
    imagen_pre, _ = preprocesamiento.preprocesar(carga.cargar_imagen(ruta)) #sí hace falta preprocesarla para este caso, no se puede mandar la original
    probabilidades = [fila[f"P({clase})"] for clase in clases]
    resultado = "ACIERTO" if fila["acierto"] else "ERROR"

    print(f"\n  Imagen {fila['numero']}: el Random Forest predice {fila['prediccion']}")
    for clase, p in zip(clases, probabilidades):
        print(f"    P({clase}) = {p:.3f}")
    print(f"  Clase real: {fila['real']} ({fila['archivo']})  -> {resultado}")

    fig, (eje_imagen, eje_barras) = plt.subplots(1, 2, figsize=(10, 4.5),
                                                 gridspec_kw={"width_ratios": [1.3, 1]})
    eje_imagen.imshow(imagen_pre, cmap="gray")
    eje_imagen.set_title(f"Predicción: {fila['prediccion']} | real: {fila['real']} -> {resultado}")
    eje_imagen.axis("off")
    colores = ["#2a7ab0" if clase == fila["prediccion"] else "#b0b0b0" for clase in clases]
    eje_barras.bar(clases, probabilidades, color=colores)
    eje_barras.set_ylim(0, 1)
    eje_barras.set_ylabel("probabilidad (fracción de árboles)")
    eje_barras.set_title("Salida del Random Forest")
    for i, p in enumerate(probabilidades):
        eje_barras.text(i, p + 0.02, f"{p:.2f}", ha="center")
    fig.suptitle(f"Imagen de test {fila['numero']}: {fila['archivo']}")
    fig.tight_layout()
    nombre = fila["archivo"].replace("/", "_").replace("\\", "_")
    ruta_figura = visualizacion.guardar_figura(fig, "clasificacion_rf", nombre)
    print(f"  Figura guardada en {ruta_figura}")
    print("  (cerrá la ventana de la figura para seguir)")
    plt.show()


def etapa_clasificacion_rf():
    # Etapa completa del modelo propio, la que llama main.py:
    #   1. Carga el Random Forest (entrenado solo con las imágenes de train; si no existe, lo entrena).
    #   2. Clasifica las imágenes de test mezcladas al azar y muestra la accuracy y la matriz de confusión.
    #   3. El usuario elige cuál de esas imágenes ver (por número, sin saber la clase) y se muestra la imagen,
    #      la predicción, las probabilidades y si acertó. Se repite hasta que el usuario quiera salir.
    
    print("\n=== Clasificación con el modelo propio (Random Forest) ===")
    guardado = cargar_modelo()
    clases = guardado["clases"]

    resultados = clasificar_test(guardado)
    mostrar_metricas(resultados, clases)

    n = len(resultados)
    while True:
        respuesta = input(f"\nElegí qué imagen ver (1 a {n}), 'a' para una al azar, "
                          f"'e' para ver los errores o 'q' para salir: ").strip().lower()
        if respuesta == "q":
            break
        if respuesta == "e":
            errores = resultados[~resultados["acierto"]]
            print(f"  {len(errores)} errores. Números: {', '.join(map(str, errores['numero']))}")
            continue
        if respuesta == "a":
            numero = random.randint(1, n)
            print(f"  Se eligió la imagen {numero}.")
        elif respuesta.isdigit() and 1 <= int(respuesta) <= n:
            numero = int(respuesta)
        else:
            print("  Opción no válida, probá de nuevo.")
            continue
        mostrar_imagen(resultados.iloc[numero - 1], clases)