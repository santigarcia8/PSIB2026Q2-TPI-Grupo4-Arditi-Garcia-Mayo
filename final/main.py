from src import carga, clasificacion


if __name__ == "__main__":
    print("TPI - Segmentación de blastómeros en embriones de FIV")
    muestra = carga.etapa_carga()

    # Clasificación del estadío con la CNN (ResNet50 entrenada en notebooks/entrenamiento_cnn.ipynb)
    clasificacion.etapa_clasificacion(muestra)

    print("\nFin del programa.")
