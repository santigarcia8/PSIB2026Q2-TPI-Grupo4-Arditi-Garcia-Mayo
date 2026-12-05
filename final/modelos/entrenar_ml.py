#Modelo propio de Machine Learning (Random Forest) para clasificar el estadío del embrión (2 vs 4 células).

#Flujo para cada imagen del dataset HumanEmbryo2.0 (Zenodo 14253170):
# 1. carga.cargar_imagen()             -> gris, float en [0, 1]
#   2. preprocesamiento.preprocesar()    -> máscara del pocillo, NLM, Rolling Ball y contraste (lo del repo)
#   3. extraer_caracteristicas()         -> vector de números que describe la imagen:
#      Todo se mide SOLO DENTRO DEL EMBRIÓN, segmentado con segmentacion.embrion_watershed (Otsu + Watershed):
#        - Forma del embrión (área relativa al pocillo, circularidad, solidez, excentricidad)
#        - Intensidad (media, desvío, asimetría, curtosis)
#        - Densidad de bordes (Canny): más células -> más membranas internas
#        - Textura GLCM (contraste, homogeneidad, energía, correlación, entropía) a 3 distancias,
#          sobre el cuadrado inscripto en el embrión
#   4. Random Forest, con hiperparámetros elegidos por validación cruzada de 5 folds sobre train.
#      Se guarda en modelos/random_forest_2vs4.joblib.

#Este archivo solo ENTRENA (con las imágenes de train)
#El dataset tiene que estar en ../data/HumanEmbryo2.0/<clase>/<train|test>/*.png (o cambiar CARPETA_DATOS).

import time #para medir cuanto tarda
from pathlib import Path
import joblib #guarda el modelo entrenado en disco
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage, stats
from skimage import measure
from skimage.feature import canny, graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier #modelo de machine learning usado
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src import carga, preprocesamiento, segmentacion

# ---------------------------------------------------------------------------
# Parámetros
# ---------------------------------------------------------------------------
CARPETA_FINAL = Path(__file__).resolve().parent.parent   # este archivo está en final/modelos/
CARPETA_DATOS = CARPETA_FINAL.parent / "data" / "HumanEmbryo2.0"
CARPETA_RESULTADOS = CARPETA_FINAL / "resultados" / "ml"
CARPETA_MODELOS = CARPETA_FINAL / "modelos"
RUTA_MODELO = CARPETA_MODELOS / "random_forest_2vs4.joblib" #donde se guarda el modelo entrenado

CLASES = ["2cell", "4cell"]      # mismas clases que la ResNet50
SEMILLA = 42 #fija al azar, asi cada corrida da exactamente lo mismo. Cualquier numero fijo sirve, usamos 42 porque es el que usamos en la CNN

NIVELES_GLCM = 16  #justificado en el TP, 32 es mucho y 8 es poco
DISTANCIAS_GLCM = [1, 3, 6] #cubre tres escalas de textura 
ANGULOS_GLCM = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]   #se promedian: no depende de cómo esté girado
SIGMA_CANNY = 1.5 #canny primero suaviza con una gaussiana de ese sigma. 1,5 ignora el ruido y la granularidad fina del citoplasma pero se conservan las membranas
AREA_MINIMA_EMBRION = 2000      #en píxeles: si la segmentación da menos, se considera fallida


# 1.Características
def segmentar_embrion(imagen_pre, mascara):
    #Máscara del embrión con la segmentación del trabajo (segmentacion.embrion_watershed: Otsu sobre el mapa
    #de desvío + Watershed). Si falla o da algo muy chico, se usa un disco en el centro del pocillo con la mitad
    #de su radio, para no perder la imagen. Esto se decidio porque el embrion suele estar mas o menos centrado en el pocillo y ocupar una fraccion parecida
    #Devuelve (mascara_embrion, segmentacion_ok).
  
    try:
        embrion = segmentacion.embrion_watershed(imagen_pre, mascara)
        if embrion.sum() >= AREA_MINIMA_EMBRION:
            return embrion, True
    except Exception:
        pass
    if mascara.sum() == 0:
        mascara = np.ones_like(mascara, dtype=bool)
    fc, cc = ndimage.center_of_mass(mascara)
    radio = np.sqrt(mascara.sum() / np.pi)
    filas, cols = np.indices(mascara.shape)
    return np.hypot(filas - fc, cols - cc) < 0.5 * radio, False #devuelve true o false para indicar si funciono la segmentacion 


def recorte_inscripto(imagen, mascara):
    #Cuadrado más grande que cabe entero dentro del embrión, centrado en su punto más interno
    #(el más lejano al borde). No incluye fondo ni zona pelúcida: la GLCM mide solo la textura de las células.
   
    distancia = ndimage.distance_transform_edt(mascara) #para cada pixel del embrion, da la distancia al borde mas cercano (punto mas adentro del embrion es el maximo)
    fila, col = np.unravel_index(distancia.argmax(), distancia.shape)
    medio = max(int(distancia.max() / np.sqrt(2)), 8)
    alto, ancho = imagen.shape
    #La GLCM se hace en una imagen rectangular porque sino mediria el contraste entre embrion y fondo y no la textura de las celulas
    return imagen[max(fila - medio, 0):min(fila + medio, alto), max(col - medio, 0):min(col + medio, ancho)]


def extraer_caracteristicas(imagen_pre, mascara):
    #Recibe la imagen preprocesada y devuelve 24 caracteristicas
    #Medido SOLO DENTRO DEL EMBRIÓN
    #el fondo, los restos y las manchas del pocillo no entran
    
    embrion, _ = segmentar_embrion(imagen_pre, mascara)
    radio = np.sqrt(embrion.sum() / np.pi) #radio de un circulo con el mismo area que el embrion

    # Interior del embrión: se erosiona para no medir el contorno externo ni la zona pelúcida
    interior = ndimage.binary_erosion(embrion, iterations=max(3, int(0.1 * radio)))
    if interior.sum() < 100: #si la erosion deja menos de 100 px, se usa el embrion entero
        interior = embrion
    valores = imagen_pre[interior]
    c = {}

    #Forma del embrión
    region = max(measure.regionprops(measure.label(embrion)), key=lambda r: r.area) #se toma la region conectad amas grande por si la mascara tiene algun pedacito suelto
    c["forma_area_relativa"] = region.area / max(mascara.sum(), 1)       #tamaño respecto del pocillo para no depender del zoom de cada imagen
    c["forma_circularidad"] = 4 * np.pi * region.area / (region.perimeter ** 2 + 1e-9) #vale 1 para un circulo perfecto, baja si el contorno es irregular
    c["forma_solidez"] = region.solidity  #baja si el contorno tiene entrantes como surcos entre celulas
    c["forma_excentricidad"] = region.eccentricity

    #Intensidad dentro del embrión (estadísticos de primer orden)
    #No miran la distribucion espacial pero aportan informacion complementaria
    c["media"] = valores.mean()
    c["desvio"] = valores.std()
    c["asimetria"] = stats.skew(valores)
    c["curtosis"] = stats.kurtosis(valores) #si tiene muchos pixeles extremos 

    #Bordes (Canny): con más células hay más membranas internas, o sea más bordes
    #Se calcula solo sobre el interior y como es una fraccion (no de una cantidad), no depende del tamaño del embrion
    bordes = canny(imagen_pre, sigma=SIGMA_CANNY, mask=interior)
    c["densidad_bordes"] = bordes[interior].mean()

    #Textura GLCM sobre el cuadrado inscripto en el embrión
    recorte = recorte_inscripto(imagen_pre, embrion)

    #Normalizacion por percentiles, asi dos embriones con distinto brillo general pero la misma textura dan la misma GLCM
    lo, hi = np.percentile(recorte, [1, 99])     

    #Cuantizacion, se pasa de [0,1] a enteros entre 0 y 15 (16 niveles)                       
    q = (np.clip((recorte - lo) / (hi - lo + 1e-9), 0, 1) * (NIVELES_GLCM - 1)).astype(np.uint8)

    #GLCM cuenta con que frecuencia aparece cada par de grises en pixeles separados por una distancia y un angulo dados
    glcm = graycomatrix(q, DISTANCIAS_GLCM, ANGULOS_GLCM, levels=NIVELES_GLCM, symmetric=True, normed=True)

    #5 metricas por 3 distancias (15 caracteristicas)
    for prop in ["contrast", "homogeneity", "energy", "correlation"]:
        for d, v in zip(DISTANCIAS_GLCM, graycoprops(glcm, prop).mean(axis=1)):
            c[f"glcm_{prop}_d{d}"] = v
    for i, d in enumerate(DISTANCIAS_GLCM): #mide que tan desordenada es la textura (entropia)
        p = glcm[:, :, i, :].mean(axis=-1)
        p = p[p > 0]
        c[f"glcm_entropia_d{d}"] = -(p * np.log2(p)).sum()

    return {k: float(v) for k, v in c.items()} #devuelve un diccionario con todo convertido a float para que el csv este limpio y ordenado

#caracteristicas: 4 de forma + 4 de intensidad + 1 de bordes + 15 de GLCM = 24 caracteristicas

def procesar_imagen(ruta):
    #Usa el preprocesamiento nuevo 
    imagen = carga.cargar_imagen(ruta)
    imagen_pre, mascara = preprocesamiento.preprocesar(imagen)
    return extraer_caracteristicas(imagen_pre, mascara)



# 2.Dataset
def listar(particion):
    #recorre el dataset y devuelve una lista de pares
    #Usa la division train/test que trae el dataset, no hay imagenes repetidas en las carpetas de test y train
    return [(ruta, etiqueta) for etiqueta, clase in enumerate(CLASES)
            for ruta in sorted((CARPETA_DATOS / clase / particion).glob("*.png"))]


def tabla_caracteristicas(particion):
    ruta_csv = CARPETA_RESULTADOS / f"caracteristicas_{particion}.csv"

    if ruta_csv.exists(): #La primera vez guarda todo en un csv y las siguientes veces se lee de ahi, si se cambian las caracteristicas hay que borrar el csv
        return pd.read_csv(ruta_csv)
    lista = listar(particion)
    print(f"Extrayendo características de {len(lista)} imágenes de {particion}...")
    inicio = time.time()

    #Procesa las imagenes en paralelo
    filas = Parallel(n_jobs=-1, verbose=5)(delayed(procesar_imagen)(r) for r, _ in lista)
    df = pd.DataFrame(filas)

    #Agrega el nombre del archivo y la etiqueta como las dos primeras columnas, para saber a que imagen corresponde cada fila
    #Se guarda la ruta relativa asi el CSV sirve en cualquier computadora
    df.insert(0, "etiqueta", [e for _, e in lista])
    df.insert(0, "archivo", [str(r.relative_to(CARPETA_DATOS)) for r, _ in lista])
    CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta_csv, index=False)
    print(f"  listo en {time.time() - inicio:.0f} s -> {ruta_csv}")
    return df



# 3.Modelos
def entrenar(X, y):
    #Usamos random forest
    #cada arbol se entrena con una muestra al azar con reposicion de las imagenes y en cada division mira solo un subconjunto al azar de caracteristicas
    #La prediccion final es la votacion de todos los arboles 

    #Para elegir los hiperparametros sin tocar el test, se divide el train en 5 partes
    #se entrena con 4 y se evalua con la quinta, y se repite 5 veces rotando cual queda afuera
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA) #shuffle para que las mezcle, las imagenes ya vienen ordenadas por clase y nombre
    busqueda = GridSearchCV(
        RandomForestClassifier(random_state=SEMILLA, n_jobs=1), #busqueda de hiperparametros
        {"n_estimators": [300, 600],             #cantidad de árboles
         "max_depth": [None, 10, 20],            #profundidad máxima de cada árbol
         "max_features": ["sqrt", 0.3],          #características que mira cada división
         "min_samples_leaf": [1, 3, 5]},         #mínimo de imágenes por hoja (evita sobreajuste)
        cv=cv, scoring="accuracy", n_jobs=-1).fit(X, y)
    #son 36 combinaciones x 5 folds = 180 entrenamientos

    #Se imprime la mejor combinacion y su accuracy promedio en validacion curzada
    print(f"Mejores hiperparámetros: {busqueda.best_params_}")
    print(f"Accuracy en validación cruzada (train): {busqueda.best_score_:.3f}")
    return busqueda.best_estimator_



#Main
def entrenar_modelo():
    #Entrenamiento completo: extrae las características de train (la primera vez; después las lee del CSV),
    #elige los hiperparámetros por validación cruzada, entrena el Random Forest con todo train y lo guarda.
    #El test no se usa (al menos no aca)
    print("\n=== Entrenamiento del modelo propio (Random Forest) ===")
    df_train = tabla_caracteristicas("train")
    columnas = [c for c in df_train.columns if c not in ("archivo", "etiqueta")]
    X_train, y_train = df_train[columnas].to_numpy(), df_train["etiqueta"].to_numpy()
    print(f"train: {X_train.shape[0]} imágenes | {len(columnas)} características")

    modelo = entrenar(X_train, y_train)

    CARPETA_MODELOS.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelo, "caracteristicas": columnas, "clases": CLASES}, RUTA_MODELO)
    print(f"Modelo guardado en {RUTA_MODELO}")
    return modelo