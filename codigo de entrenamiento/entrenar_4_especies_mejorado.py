"""
Entrenamiento mejorado para 4 especies con:
- Data augmentation agresivo
- Class weights para balanceo
- Mejor regularización
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

def crear_modelo_mejorado(num_classes=4):
    """Crear modelo mejorado con mejor regularización"""

    print(f"Creando modelo mejorado para {num_classes} especies...")

    model = models.Sequential([
        # Entrada
        layers.Input(shape=(224, 224, 3)),

        # Bloque 1 - Más dropout
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.35),  # Aumentado de 0.25

        # Bloque 2
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.40),  # Aumentado de 0.25

        # Bloque 3
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.45),  # Aumentado de 0.25

        # Bloque 4
        layers.Conv2D(256, (3, 3), activation='relu'),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),

        # Clasificador con más regularización
        layers.Dense(512, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l1_l2(l1=1e-4, l2=1e-3)),  # Más fuerte
        layers.BatchNormalization(),
        layers.Dropout(0.65),  # Aumentado de 0.5

        layers.Dense(256, activation='relu',
                    kernel_regularizer=tf.keras.regularizers.l1_l2(l1=1e-4, l2=1e-3)),  # Más fuerte
        layers.Dropout(0.65),  # Aumentado de 0.5

        # Salida
        layers.Dense(num_classes, activation='softmax')
    ])

    return model

def configurar_generadores_mejorados(data_dir, batch_size=10):
    """Configurar generadores con data augmentation agresivo"""

    print(f"Configurando generadores mejorados con batch_size={batch_size}...")

    # Data augmentation AGRESIVO para entrenamiento
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=60,        # Aumentado de 40
        width_shift_range=0.3,    # Aumentado de 0.2
        height_shift_range=0.3,   # Aumentado de 0.2
        shear_range=0.3,          # Aumentado de 0.2
        zoom_range=0.3,           # Aumentado de 0.2
        horizontal_flip=True,
        vertical_flip=True,       # NUEVO - flip vertical
        brightness_range=[0.6, 1.4], # Más rango
        channel_shift_range=0.2,  # NUEVO - cambios de color
        fill_mode='reflect',      # Mejor que 'nearest'
        validation_split=0.2
    )

    # Solo rescaling para validación
    val_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    return train_generator, val_generator

def calcular_class_weights(train_generator):
    """Calcular class weights para balanceo"""

    print("Calculando class weights para balanceo...")

    # Contar samples por clase
    class_counts = {}
    for class_name, class_idx in train_generator.class_indices.items():
        class_counts[class_idx] = np.sum(train_generator.classes == class_idx)

    print("Distribución de clases:")
    for class_name, class_idx in train_generator.class_indices.items():
        count = class_counts[class_idx]
        print(f"  {class_name}: {count} muestras")

    # Calcular weights inversamente proporcionales
    total_samples = train_generator.samples
    num_classes = len(train_generator.class_indices)

    class_weights = {}
    for class_idx, count in class_counts.items():
        weight = total_samples / (num_classes * count)
        class_weights[class_idx] = weight

    print("Class weights calculados:")
    for class_name, class_idx in train_generator.class_indices.items():
        weight = class_weights[class_idx]
        print(f"  {class_name}: {weight:.3f}")

    return class_weights

def entrenar_modelo_mejorado(data_dir="hongos_4_especies_chilenas"):
    """Entrenar modelo mejorado"""

    print("ENTRENAMIENTO MEJORADO - 4 ESPECIES CHILENAS")
    print("=" * 55)

    # Verificar datos
    if not os.path.exists(data_dir):
        print(f"ERROR: No existe directorio {data_dir}")
        return None

    # Contar archivos por especie
    data_path = Path(data_dir)
    folders = [d for d in data_path.iterdir() if d.is_dir()]

    print(f"Directorios encontrados: {len(folders)}")
    total_files = 0
    for folder in folders:
        count = len(list(folder.glob('*.jpg')))
        total_files += count
        print(f"  {folder.name}: {count} imagenes")

    # Configurar modelo
    num_classes = len(folders)
    model = crear_modelo_mejorado(num_classes)

    # Configurar datos con batch size menor para más variabilidad
    batch_size = 8  # Reducido para más variabilidad
    train_gen, val_gen = configurar_generadores_mejorados(data_dir, batch_size)

    # Calcular class weights
    class_weights = calcular_class_weights(train_gen)

    # Compilar con learning rate más bajo
    model.compile(
        optimizer=optimizers.AdamW(learning_rate=0.0005),  # Reducido de 0.0008
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\nArquitectura del modelo mejorado:")
    model.summary()

    print(f"\nDatos configurados:")
    print(f"  Entrenamiento: {train_gen.samples} imagenes")
    print(f"  Validacion: {val_gen.samples} imagenes")
    print(f"  Clases: {list(train_gen.class_indices.keys())}")

    # Callbacks mejorados
    callbacks_list = [
        callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=20,  # Más paciencia
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.3,   # Más agresivo
            patience=10,  # Más paciencia
            min_lr=1e-8,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            'modelo_hongos_4_especies_mejorado.h5',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]

    print(f"\nIniciando entrenamiento mejorado...")
    print("Mejoras implementadas:")
    print(f"  Data augmentation agresivo (60° rotación, 30% shifts, flips)")
    print(f"  Class weights para balanceo")
    print(f"  Dropout aumentado (0.35-0.65)")
    print(f"  Regularización L1/L2 más fuerte")
    print(f"  Learning rate reducido: 0.0005")
    print(f"  Batch size menor: {batch_size}")

    # Entrenar con class weights
    history = model.fit(
        train_gen,
        epochs=60,  # Más épocas por el learning rate menor
        validation_data=val_gen,
        callbacks=callbacks_list,
        class_weight=class_weights,  # CLAVE para el balanceo
        verbose=1
    )

    # Evaluar
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)

    print(f"\nRESULTADO FINAL MEJORADO:")
    print(f"  Precision en validacion: {val_acc:.4f}")

    estado = "EXCELENTE" if val_acc > 0.80 else "BUENO" if val_acc > 0.65 else "MEJORABLE"
    print(f"  Estado: {estado}")

    return model, history, val_acc

def crear_graficas_comparativa(history):
    """Crear gráficas del entrenamiento mejorado"""

    if history is None:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Precisión
    ax1.plot(history.history['accuracy'], label='Entrenamiento', linewidth=2, color='blue')
    ax1.plot(history.history['val_accuracy'], label='Validacion', linewidth=2, color='red')
    ax1.set_title('Precisión - Modelo Mejorado (4 Especies)', fontsize=14)
    ax1.set_xlabel('Epoca')
    ax1.set_ylabel('Precision')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Pérdida
    ax2.plot(history.history['loss'], label='Entrenamiento', linewidth=2, color='blue')
    ax2.plot(history.history['val_loss'], label='Validacion', linewidth=2, color='red')
    ax2.set_title('Pérdida - Modelo Mejorado', fontsize=14)
    ax2.set_xlabel('Epoca')
    ax2.set_ylabel('Perdida')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('entrenamiento_4_especies_mejorado.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("Graficas guardadas: entrenamiento_4_especies_mejorado.png")

def evaluar_modelo_mejorado(model, data_dir):
    """Evaluar modelo mejorado y crear matriz de confusión"""

    print("\nEVALUACION MODELO MEJORADO")
    print("=" * 45)

    # Generador de test
    test_datagen = ImageDataGenerator(rescale=1./255)

    test_generator = test_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=32,
        class_mode='categorical',
        shuffle=False
    )

    print(f"Evaluando modelo mejorado en {test_generator.samples} imagenes...")

    # Predicciones
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes

    # Nombres clases
    class_names = list(test_generator.class_indices.keys())
    print(f"Clases: {class_names}")

    # Matriz confusion
    cm = confusion_matrix(true_classes, predicted_classes)

    # Reporte
    print("\nREPORTE DE CLASIFICACION MEJORADO:")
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
        cmap='Greens',  # Color diferente para distinguir
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Número de Predicciones'}
    )
    plt.title('Matriz de Confusión - MODELO MEJORADO\n4 Especies Hongos Chilenos', fontsize=16)
    plt.xlabel('Prediccion', fontsize=12)
    plt.ylabel('Real', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('matriz_confusion_4_especies_MEJORADO.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("Matriz guardada: matriz_confusion_4_especies_MEJORADO.png")

    # Comparación detallada por especie
    print("\nCOMPARACION DETALLADA POR ESPECIE:")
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
        print()

    # Accuracy promedio
    avg_accuracy = np.mean(accuracy_por_especie)
    print(f"PRECISION PROMEDIO POR ESPECIE: {avg_accuracy:.3f}")

    return cm, avg_accuracy

def main():
    """Entrenamiento completo mejorado"""

    try:
        # Entrenar modelo mejorado
        modelo, history, accuracy = entrenar_modelo_mejorado()

        if modelo is None:
            print("Error en entrenamiento")
            return

        # Crear gráficas
        crear_graficas_comparativa(history)

        # Evaluar modelo mejorado
        matriz, avg_accuracy = evaluar_modelo_mejorado(modelo, "hongos_4_especies_chilenas")

        print("\nENTRENAMIENTO MEJORADO COMPLETADO!")
        print("Archivos generados:")
        print("  - modelo_hongos_4_especies_mejorado.h5")
        print("  - entrenamiento_4_especies_mejorado.png")
        print("  - matriz_confusion_4_especies_MEJORADO.png")

        print(f"\nRESULTADOS FINALES:")
        print(f"Precision global: {accuracy:.4f}")
        print(f"Precision promedio por especie: {avg_accuracy:.4f}")

        if avg_accuracy > 0.70:
            print("EXITO! Mejora significativa lograda!")
        elif avg_accuracy > 0.50:
            print("Mejora parcial. Considerar más datos o técnicas avanzadas.")
        else:
            print("Necesita más trabajo. Probar técnicas adicionales.")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    main()