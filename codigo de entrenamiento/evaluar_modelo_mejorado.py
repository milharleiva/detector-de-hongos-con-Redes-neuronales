"""
Evaluar modelo mejorado y generar matriz de confusion
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def evaluar_modelo_mejorado():
    """Evaluar modelo mejorado rapidamente"""

    print("EVALUACION RAPIDA - MODELO MEJORADO")
    print("=" * 45)

    # Cargar modelo mejorado
    print("Cargando modelo mejorado...")
    model = tf.keras.models.load_model('modelo_hongos_4_especies_mejorado.h5')

    # Configurar generador de datos
    data_dir = "hongos_4_especies_chilenas"

    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    print(f"Evaluando modelo mejorado en {test_generator.samples} imagenes...")
    print(f"Clases: {list(test_generator.class_indices.keys())}")

    # Evaluar modelo
    val_loss, val_acc = model.evaluate(test_generator, verbose=0)

    print(f"\nRESULTADO MODELO MEJORADO:")
    print(f"  Precision: {val_acc:.4f}")

    estado = "EXCELENTE" if val_acc > 0.80 else "BUENO" if val_acc > 0.65 else "MEJORABLE"
    print(f"  Estado: {estado}")

    # Generar predicciones
    print("\nGenerando predicciones...")
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes

    # Nombres clases
    class_names = list(test_generator.class_indices.keys())

    # Matriz confusion
    cm = confusion_matrix(true_classes, predicted_classes)

    # Reporte de clasificacion
    print("\nREPORTE MODELO MEJORADO:")
    report = classification_report(
        true_classes,
        predicted_classes,
        target_names=class_names,
        digits=3
    )
    print(report)

    # Visualizar matriz
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Número de Predicciones'},
        annot_kws={'size': 14}
    )
    plt.title('MATRIZ DE CONFUSIÓN - MODELO MEJORADO\n4 Especies Hongos Chilenos', fontsize=16, fontweight='bold')
    plt.xlabel('Predicción', fontsize=14)
    plt.ylabel('Real', fontsize=14)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('matriz_confusion_MEJORADO.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("Matriz guardada: matriz_confusion_MEJORADO.png")

    # Analisis por especie
    print("\nANALISIS DETALLADO MODELO MEJORADO:")
    print("-" * 50)
    accuracy_por_especie = []

    for i, especie in enumerate(class_names):
        verdaderos_pos = cm[i, i]
        total_reales = cm[i, :].sum()
        total_predichos = cm[:, i].sum()

        precision = verdaderos_pos / total_predichos if total_predichos > 0 else 0
        recall = verdaderos_pos / total_reales if total_reales > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        accuracy_por_especie.append(recall)

        print(f"{especie}:")
        print(f"  Muestras: {total_reales}")
        print(f"  Correctas: {verdaderos_pos}")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall: {recall:.3f}")
        print(f"  F1-Score: {f1:.3f}")

        # Calcular mejora vs modelo anterior
        if especie == 'agaricus_campestris':
            mejora = "MANTUVO" if precision > 0.99 else "NECESITA MEJORA"
        elif especie == 'amanita_muscaria':
            mejora = "GRAN MEJORA" if recall > 0.60 else "MEJORA MODERADA" if recall > 0.40 else "NECESITA TRABAJO"
        elif especie == 'lactarius_deliciosus':
            mejora = "GRAN MEJORA" if recall > 0.60 else "MEJORA MODERADA" if recall > 0.40 else "NECESITA TRABAJO"
        else:
            mejora = "BUENO" if recall > 0.80 else "MEJORABLE"

        print(f"  Mejora: {mejora}")
        print()

    # Accuracy promedio
    avg_accuracy = np.mean(accuracy_por_especie)
    print(f"PRECISION PROMEDIO POR ESPECIE: {avg_accuracy:.3f}")

    # Comparacion con modelo anterior
    print(f"\nCOMPARACION CON MODELO ANTERIOR:")
    print(f"Modelo anterior: ~0.577 precision")
    print(f"Modelo mejorado: {val_acc:.3f} precision")
    if val_acc > 0.577:
        mejora_general = ((val_acc - 0.577) / 0.577) * 100
        print(f"MEJORA: +{mejora_general:.1f}%")
    else:
        print("Sin mejora significativa")

    return cm, val_acc

if __name__ == "__main__":
    try:
        matriz, accuracy = evaluar_modelo_mejorado()
        print(f"\nEVALUACION COMPLETADA!")
        print(f"Precision final modelo mejorado: {accuracy:.4f}")

        if accuracy > 0.80:
            print("EXCELENTE! Modelo mejorado significativamente!")
        elif accuracy > 0.65:
            print("BUENO! Mejoras visibles en el modelo.")
        else:
            print("Modelo necesita mas trabajo.")

    except Exception as e:
        print(f"Error en evaluacion: {e}")