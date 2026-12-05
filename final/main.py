from src import carga, clasificacion, clasificacion_rf


if __name__ == "__main__":
    print("TPI - Segmentación de blastómeros en embriones de FIV")
    muestra = carga.etapa_carga()

    # Clasificación del estadío con la CNN (ResNet50 entrenada en notebooks/entrenamiento_cnn.ipynb)
    clasificacion.etapa_clasificacion(muestra)

    # Clasificación del estadío con el modelo propio (Random Forest entrenado en modelos/entrenar_ml.py):
    # test con todas las imágenes de test + clasificación de una imagen elegida
    clasificacion_rf.etapa_clasificacion_rf()
    print("\nFin del programa.")
