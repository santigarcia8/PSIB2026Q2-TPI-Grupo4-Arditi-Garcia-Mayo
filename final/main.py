from src import carga, clasificacion, clasificacion_rf, preprocesamiento


if __name__ == "__main__":
    print("TPI - Segmentación de blastómeros en embriones de FIV con Machine y Deep Learning")
    muestra = carga.etapa_carga()
    
    preprocesamiento.etapa_preprocesamiento(muestra)

    # Clasificación del estadío con la CNN (ResNet50 entrenada en notebooks/entrenamiento_cnn.ipynb)
    clasificacion.etapa_clasificacion()

    # Clasificación del estadío con el modelo propio (Random Forest entrenado en modelos/entrenar_ml.py):
    # test con todas las imágenes de test + clasificación de una imagen elegida
    clasificacion_rf.etapa_clasificacion_rf()
    print("\nFin del programa.")
