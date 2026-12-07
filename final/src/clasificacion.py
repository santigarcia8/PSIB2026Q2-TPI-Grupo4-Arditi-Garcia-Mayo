import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from PIL import Image
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix)
from torchvision import models, transforms

from src import carga, preprocesamiento, visualizacion

# Clases en el mismo orden que en el entrenamiento: la salida 0 de la red es 2cell, la 1 es 4cell y la 2 es 8cell
CLASES = ["2cell", "4cell", "8cell"]

# Pesos entrenados en notebooks/entrenamiento_cnn.ipynb (ResNet50, transfer learning en 2 fases)
RUTA_PESOS = Path(__file__).resolve().parent.parent / "modelos" / "resnet50_2_4_8.pth"

# Media y desvío de los niveles de gris del set de train (Celda 6 del notebook, con las 3 clases).
# Hay que normalizar igual que en el entrenamiento: si no, la red ve imágenes "distintas" a las que aprendió.
MEDIA = 0.2025
DESVIO = 0.2379
TAM_ENTRADA = 224   # tamaño de entrada de la ResNet50
BATCH = 32          # cuántas imágenes se pasan juntas por la red

# Misma semilla que el Random Forest (entrenar_ml.SEMILLA): con la misma semilla y el mismo listado de imágenes,
# el número de cada imagen de test es el mismo en los dos modelos.
SEMILLA = 42

# El dataset está en ../data/HumanEmbryo2.0/<clase>/<train|test>/*.png, al lado de la carpeta final (igual que en entrenar_ml.py)
CARPETA_DATOS = Path(__file__).resolve().parent.parent.parent / "data" / "HumanEmbryo2.0"
CARPETA_RESULTADOS = visualizacion.CARPETA_RESULTADOS / "cnn"
# Las imágenes de test ya preprocesadas se guardan acá, para no repetir el preprocesamiento (lento) en cada corrida.
# Si se cambia el preprocesamiento, hay que borrar esta carpeta.
CARPETA_PREPROCESADAS = CARPETA_RESULTADOS / "test_preprocesado"


# 1. Modelo
def cargar_modelo():
    #Arma la ResNet50 con la misma arquitectura del entrenamiento y le carga los pesos entrenados.
    #weights=None: no hace falta bajar los pesos de ImageNet, se pisan con los nuestros.
    modelo = models.resnet50(weights=None)
    modelo.fc = nn.Linear(modelo.fc.in_features, len(CLASES))   # última capa: 2048 -> 3 clases
    modelo.load_state_dict(torch.load(RUTA_PESOS, map_location="cpu"))   # map_location: funciona sin GPU
    modelo.eval()   # modo evaluación: batch norm usa lo aprendido y no se actualiza
    return modelo


def armar_transformacion():
    #Las mismas transformaciones que validación y test en el notebook (sin aumentación)
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),          # gris -> 3 canales iguales (la red espera RGB)
        transforms.Resize((TAM_ENTRADA, TAM_ENTRADA)),
        transforms.ToTensor(),                                # [0, 255] -> [0, 1], forma (3, 224, 224)
        transforms.Normalize(mean=[MEDIA] * 3, std=[DESVIO] * 3),
    ])


# 2. Imágenes de test
def listar_test():
    #Lista de (ruta, etiqueta) de las imágenes de test, mezcladas al azar con semilla fija.
    #El listado se arma igual que en entrenar_ml.listar (clases en orden, archivos ordenados por nombre) y se mezcla
    #igual que en clasificacion_rf.clasificar_test, así cada número es siempre la misma imagen en los dos modelos.
    lista = [(ruta, etiqueta) for etiqueta, clase in enumerate(CLASES)
             for ruta in sorted((CARPETA_DATOS / clase / "test").glob("*.png"))]
    if not lista:
        raise FileNotFoundError(f"No se encontraron imágenes de test en {CARPETA_DATOS}")
    orden = list(range(len(lista)))
    random.Random(SEMILLA).shuffle(orden)
    return [lista[i] for i in orden]


def ruta_preprocesada(ruta):
    #Dónde se guarda la versión preprocesada de una imagen de test: <clase>_test_<archivo>.png
    return CARPETA_PREPROCESADAS / "_".join(ruta.relative_to(CARPETA_DATOS).parts)


def _preprocesar_y_guardar(ruta):
    #Preprocesa una imagen con el preprocesamiento del repo y la guarda como PNG de 8 bits, que es el formato
    #con el que se entrenó la red (el notebook hizo lo mismo con preprocesar_dataset). Si ya existe, la saltea.
    destino = ruta_preprocesada(ruta)
    if not destino.exists():
        imagen_pre, _ = preprocesamiento.preprocesar(carga.cargar_imagen(ruta))
        Image.fromarray(np.round(imagen_pre * 255).astype(np.uint8)).save(destino)


def preprocesar_test(lista):
    #Preprocesa en paralelo las imágenes de test que todavía no están guardadas
    CARPETA_PREPROCESADAS.mkdir(parents=True, exist_ok=True)
    faltan = [ruta for ruta, _ in lista if not ruta_preprocesada(ruta).exists()]
    if faltan:
        print(f"Preprocesando {len(faltan)} imágenes de test (la primera vez tarda unos minutos)...")
        Parallel(n_jobs=-1, verbose=5)(delayed(_preprocesar_y_guardar)(ruta) for ruta in faltan)


# 3. Clasificación
def clasificar_test(modelo, lista):
    #Pasa las imágenes de test por la red, de a lotes. La red da un puntaje por clase y softmax los convierte
    #en probabilidades que suman 1. Devuelve un DataFrame en el orden mezclado: numero (1 a N), archivo,
    #clase real, predicción, probabilidades y si acertó (el mismo formato que el del Random Forest).
    transformacion = armar_transformacion()
    probabilidades = []
    with torch.no_grad():   # no se entrena: no hacen falta gradientes
        for i in range(0, len(lista), BATCH):
            lote = torch.stack([transformacion(Image.open(ruta_preprocesada(ruta)).convert("L"))
                                for ruta, _ in lista[i:i + BATCH]])
            probabilidades.append(torch.softmax(modelo(lote), dim=1).numpy())
    probabilidades = np.concatenate(probabilidades)

    resultados = pd.DataFrame({
        "numero": np.arange(1, len(lista) + 1),
        "archivo": [str(ruta.relative_to(CARPETA_DATOS)) for ruta, _ in lista],
        "real": [CLASES[etiqueta] for _, etiqueta in lista],
        "prediccion": [CLASES[i] for i in probabilidades.argmax(axis=1)],
    })
    for i, clase in enumerate(CLASES):
        resultados[f"P({clase})"] = probabilidades[:, i]
    resultados["acierto"] = resultados["real"] == resultados["prediccion"]
    return resultados


def mostrar_metricas(resultados):
    #Accuracy de las imágenes de test, reporte por clase y matriz de confusión (guardada en resultados/cnn)
    n = len(resultados)
    aciertos = int(resultados["acierto"].sum())
    print(f"\nImágenes de test analizadas: {n} (mezcladas al azar)")
    print(f"Aciertos: {aciertos} de {n}")
    print(f"ACCURACY EN TEST: {accuracy_score(resultados['real'], resultados['prediccion']):.3f}\n")
    print(classification_report(resultados["real"], resultados["prediccion"], labels=CLASES, digits=3))

    fig, eje = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(confusion_matrix(resultados["real"], resultados["prediccion"], labels=CLASES),
                           display_labels=CLASES).plot(ax=eje, cmap="Blues", colorbar=False)
    eje.set_title(f"CNN (ResNet50) en test (accuracy {aciertos / n:.3f})")
    eje.set_xlabel("predicción")
    eje.set_ylabel("clase real")
    fig.tight_layout()
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    ruta_matriz = CARPETA_RESULTADOS / "matriz_confusion_test.png"
    fig.savefig(ruta_matriz, dpi=110)
    plt.close(fig)   # no se muestra: se guarda y se cierra

    ruta_csv = CARPETA_RESULTADOS / "predicciones_test.csv"
    resultados.to_csv(ruta_csv, index=False)
    print(f"Matriz de confusión guardada en {ruta_matriz}")
    print(f"Predicción de cada imagen guardada en {ruta_csv}")


def mostrar_imagen(fila):
    #Guarda la figura de una imagen de test ya clasificada: la preprocesada y la salida de la red.
    ruta = CARPETA_DATOS / fila["archivo"]
    imagen_pre = np.asarray(Image.open(ruta_preprocesada(ruta)).convert("L"), dtype=float) / 255
    probabilidades = [fila[f"P({clase})"] for clase in CLASES]
    resultado = "ACIERTO" if fila["acierto"] else "ERROR"

    print(f"\n  Imagen {fila['numero']}: la CNN predice {fila['prediccion']}")
    for clase, p in zip(CLASES, probabilidades):
        print(f"    P({clase}) = {p:.3f}")
    print(f"  Clase real: {fila['real']} ({fila['archivo']})  -> {resultado}")

    fig, (eje_imagen, eje_barras) = plt.subplots(1, 2, figsize=(10, 4.5),
                                                 gridspec_kw={"width_ratios": [1.3, 1]})
    eje_imagen.imshow(imagen_pre, cmap="gray")
    eje_imagen.set_title(f"Predicción: {fila['prediccion']} | real: {fila['real']} -> {resultado}")
    eje_imagen.axis("off")
    colores = ["#2a7ab0" if clase == fila["prediccion"] else "#b0b0b0" for clase in CLASES]
    eje_barras.bar(CLASES, probabilidades, color=colores)
    eje_barras.set_ylim(0, 1)
    eje_barras.set_ylabel("probabilidad (softmax)")
    eje_barras.set_title("Salida de la CNN")
    for i, p in enumerate(probabilidades):
        eje_barras.text(i, p + 0.02, f"{p:.2f}", ha="center")
    fig.suptitle(f"Imagen de test {fila['numero']}: {fila['archivo']}")
    fig.tight_layout()
    nombre = fila["archivo"].replace("/", "_").replace("\\", "_")
    ruta_figura = visualizacion.guardar_figura(fig, "clasificacion_cnn", nombre)
    plt.close(fig)
    print(f"  Figura guardada en {ruta_figura}")


def etapa_clasificacion():
    # Etapa completa de la CNN, la que llama main.py:
    #   1. Carga la ResNet50 con los pesos entrenados.
    #   2. Preprocesa (una sola vez) las imágenes de test y las clasifica, mezcladas al azar con la misma semilla
    #      que el Random Forest. Muestra la accuracy y la matriz de confusión (guardada en resultados/cnn).
    #   3. El usuario elige cuál de esas imágenes ver (por número, sin saber la clase) y se guarda la figura con la
    #      imagen, la predicción, las probabilidades y si acertó. Se repite hasta que el usuario quiera salir.
    print("\n=== Clasificación con CNN (ResNet50) ===")
    print("ResNet50 con transfer learning, entrenada para distinguir 2, 4 y 8 células.")

    modelo = cargar_modelo()
    lista = listar_test()
    preprocesar_test(lista)
    resultados = clasificar_test(modelo, lista)
    mostrar_metricas(resultados)

    n = len(resultados)
    while True:
        respuesta = input(f"\nElegí qué imagen ver (1 a {n}), 'a' para una al azar, "
                          f"'e' para ver los errores o presioná Enter para salir: ").strip().lower()
        if respuesta == "":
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
        mostrar_imagen(resultados.iloc[numero - 1])