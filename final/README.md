# Clasificación del estadío de embriones humanos en FIV

Trabajo Práctico Final de 16.63 - Procesamiento de Señales e Imágenes Biomédicas (ITBA).

**Grupo 4:** Arditi, Agustina Sara (65706) · Garcia, Santiago (65256) · Mayo, Olivia (65553)

## Descripción

El algoritmo clasifica imágenes de microscopía de embriones humanos en tres estadíos (2, 4 y 8 células). Compara dos modelos:

- **ResNet50** preentrenada en ImageNet y ajustada por *transfer learning*.
- **Random Forest** entrenado sobre 24 características de forma, intensidad, bordes y textura (GLCM).

## Etapas

1. **Preprocesamiento:** máscara del pocillo, Non-Local Means, Rolling Ball y estiramiento de contraste.
2. **Segmentación del embrión** (para el Random Forest): Otsu sobre el mapa de desvío local y Watershed.
3. **Clasificación:** con la CNN y con el Random Forest.
4. **Evaluación:** sobre 300 imágenes de prueba (100 por clase).

## Estructura

| Archivo | Contenido |
|---|---|
| `main.py` | Programa principal |
| `src/carga.py` | Lectura y normalización de imágenes |
| `src/preprocesamiento.py` | Preprocesamiento |
| `src/segmentacion.py` | Segmentación del embrión |
| `src/visualizacion.py` | Figuras |
| `src/clasificacion.py` | Clasificación con la ResNet50 |
| `src/clasificacion_rf.py` | Clasificación con el Random Forest |
| `notebooks/entrenamiento_cnn.ipynb` | Entrenamiento de la CNN (Google Colab) |
| `modelos/entrenar_ml.py` | Entrenamiento del Random Forest |
| `modelos/resnet50_2_4_8.pth` | Pesos de la ResNet50 |
| `modelos/random_forest_2_4_8.joblib` | Random Forest entrenado |
| `resultados/` | Figuras, características y predicciones |

## Datos

Se usa **HumanEmbryo2.0**: https://zenodo.org/records/14253170

El dataset se debe ubicar en una carpeta `data/`, al mismo nivel que la carpeta del código:

```
data/
└── HumanEmbryo2.0/
    ├── 2cell/
    │   ├── train/
    │   └── test/
    ├── 4cell/
    │   ├── train/
    │   └── test/
    └── 8cell/
        ├── train/
        └── test/
```

## Instalación

Requiere Python 3.

```bash
pip install numpy scipy pandas matplotlib scikit-image scikit-learn joblib torch torchvision
```

## Ejecución

Desde la carpeta del código:

```bash
python main.py
```

El programa ejecuta la carga, el preprocesamiento, la clasificación con la CNN y la clasificación con el Random Forest. En la etapa del Random Forest se puede ingresar:

- un número de 1 a 300 para ver esa imagen de prueba,
- `a` para una al azar,
- `e` para listar los errores,
- Enter para salir.

La figura de cada imagen elegida se guarda en `resultados/` y su ruta se muestra en la terminal.


## Referencia del dataset

Presacan, O., et al. (2025). Merging synthetic and real embryo data for advanced AI predictions. *Scientific Reports, 15*, 9805. https://doi.org/10.1038/s41598-025-94680-0