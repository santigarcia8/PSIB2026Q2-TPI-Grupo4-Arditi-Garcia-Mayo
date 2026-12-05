from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from src import carga, preprocesamiento, visualizacion

# Clases en el mismo orden que en el entrenamiento: la salida 0 de la red es 2cell y la 1 es 4cell
CLASES = ["2cell", "4cell"]

# Pesos entrenados en notebooks/entrenamiento_cnn.ipynb (ResNet50, transfer learning en 2 fases)
RUTA_PESOS = Path(__file__).resolve().parent.parent / "modelos" / "resnet50_2vs4.pth"

# Media y desvío de los niveles de gris del set de train (Celda 6 del notebook).
# Hay que normalizar igual que en el entrenamiento: si no, la red ve imágenes "distintas" a las que aprendió.
MEDIA = 0.1997
DESVIO = 0.2347
TAM_ENTRADA = 224   # tamaño de entrada de la ResNet50


def etapa_clasificacion(muestra):
    """
    Etapa completa de clasificación, la que llama main.py. Recibe la lista de (ruta, estadio) que devuelve
    carga.etapa_carga. Arma la ResNet50 y le carga los pesos entrenados (una sola vez). Después, el usuario
    elige una imagen: se preprocesa igual que en el entrenamiento, la red predice si es de 2 o 4 células y
    se muestra la imagen con la predicción y la probabilidad de cada clase. Se repite hasta que el usuario
    quiera salir.
    """
    print("\n=== Etapa: clasificación del estadío (CNN) ===")
    print("ResNet50 con transfer learning, entrenada para distinguir 2 células de 4 células.")

    # 1. Armar la red con la misma arquitectura del entrenamiento y cargarle los pesos.
    #    weights=None: no hace falta bajar los pesos de ImageNet, se pisan con los nuestros.
    modelo = models.resnet50(weights=None)
    modelo.fc = nn.Linear(modelo.fc.in_features, len(CLASES))   # última capa: 2048 -> 2 clases
    modelo.load_state_dict(torch.load(RUTA_PESOS, map_location="cpu"))   # map_location: funciona sin GPU
    modelo.eval()   # modo evaluación: batch norm usa lo aprendido y no se actualiza

    # 2. Las mismas transformaciones que validación y test en el notebook (sin aumentación)
    transformacion = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),          # gris -> 3 canales iguales (la red espera RGB)
        transforms.Resize((TAM_ENTRADA, TAM_ENTRADA)),
        transforms.ToTensor(),                                # [0, 255] -> [0, 1], forma (3, 224, 224)
        transforms.Normalize(mean=[MEDIA] * 3, std=[DESVIO] * 3),
    ])
    estadio_real = {ruta: estadio for ruta, estadio in muestra}

    while True:
        ruta = preprocesamiento.elegir_imagen(muestra)

        # 3. Preprocesar como en el entrenamiento: preprocesar() de la etapa 1 y pasar a 8 bits
        imagen = carga.cargar_imagen(ruta)
        imagen_pre, _ = preprocesamiento.preprocesar(imagen)
        imagen_8bits = Image.fromarray(np.round(imagen_pre * 255).astype(np.uint8))

        # 4. Predecir: la red da un puntaje por clase y softmax los convierte en probabilidades que suman 1
        entrada = transformacion(imagen_8bits).unsqueeze(0)   # agrega la dimensión del lote: (1, 3, 224, 224)
        with torch.no_grad():                                 # no se entrena: no hacen falta gradientes
            probabilidades = torch.softmax(modelo(entrada), dim=1)[0].numpy()
        prediccion = CLASES[int(np.argmax(probabilidades))]

        real = estadio_real.get(ruta)   # None si es una imagen de afuera de la muestra
        texto_real = f" | real: {real}" if real else ""
        print(f"\n  {ruta.name}: predicción {prediccion}{texto_real}")
        for clase, p in zip(CLASES, probabilidades):
            print(f"    P({clase}) = {p:.3f}")
        if real and real not in CLASES:
            print(f"  Atención: la red solo distingue {' y '.join(CLASES)}; esta imagen es {real}.")

        # 5. Figura: imagen preprocesada con la predicción y barras con la probabilidad de cada clase
        fig, (eje_imagen, eje_barras) = plt.subplots(1, 2, figsize=(10, 4.5),
                                                     gridspec_kw={"width_ratios": [1.3, 1]})
        eje_imagen.imshow(imagen_pre, cmap="gray")
        eje_imagen.set_title(f"Predicción: {prediccion}{texto_real}")
        eje_imagen.axis("off")
        colores = ["#2a7ab0" if clase == prediccion else "#b0b0b0" for clase in CLASES]
        eje_barras.bar(CLASES, probabilidades, color=colores)
        eje_barras.set_ylim(0, 1)
        eje_barras.set_ylabel("probabilidad")
        eje_barras.set_title("Salida de la red (softmax)")
        for x, p in enumerate(probabilidades):
            eje_barras.text(x, p + 0.02, f"{p:.2f}", ha="center")
        fig.suptitle(f"Clasificación con CNN: {ruta.name}")
        fig.tight_layout()
        ruta_figura = visualizacion.guardar_figura(fig, "clasificacion", ruta.name)
        print(f"  Figura guardada en {ruta_figura}")
        print("  (cerrá la ventana de la figura para seguir)")
        plt.show()

        respuesta = input("\n¿Querés clasificar otra imagen? (s/n): ").strip().lower()
        if respuesta != "s":
            break
