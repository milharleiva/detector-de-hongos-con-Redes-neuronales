# 🍄 Detector de Hongos Chilenos

**Sistema de identificación automática de especies de hongos chilenos usando Deep Learning**

![Modelo de IA](https://img.shields.io/badge/Modelo-74.5%25%20Precisión-brightgreen)
![Especies](https://img.shields.io/badge/Especies-4%20Chilenas-blue)
![Framework](https://img.shields.io/badge/Framework-TensorFlow%2FKeras-orange)
![Interface](https://img.shields.io/badge/Web%20App-Flask-lightblue)

---

## 📋 Descripción

Sistema de inteligencia artificial que identifica **4 especies de hongos chilenos** a partir de fotografías. Utiliza una red neuronal convolucional (CNN) entrenada con **839 imágenes** reales obtenidas de iNaturalist Chile, logrando una **precisión del 74.5%**.

### 🎯 Especies Reconocidas

| Especie | Nombre Común | Toxicidad | Hábitat |
|---------|--------------|-----------|---------|
| **Agaricus campestris** | Champiñón silvestre | 🟢 COMESTIBLE | Praderas y pastizales |
| **Amanita muscaria** | Matamoscas | 🔴 TÓXICO | Bosques de pino y eucalipto |
| **Lactarius deliciosus** | Níscalo | 🟢 COMESTIBLE | Bosques de pino |
| **Suillus luteus** | Hongo del pino | 🟢 COMESTIBLE | Bajo pinos |

---

## 🚀 Inicio Rápido

### Ejecutar la Aplicación Web
```bash
# 1. Navegar al directorio
cd "modelo para detectar hongos"

# 2. Ejecutar aplicación web
python app_web.py

# 3. Abrir navegador en: http://localhost:5000
```

### Re-entrenar el Modelo
```bash
# 1. Ir a entrenamiento
cd "codigo de entrenamiento"

# 2. Entrenar modelo mejorado
python entrenar_4_especies_mejorado.py

# 3. Evaluar resultados
python evaluar_modelo_mejorado.py
```

---

## 📁 Estructura del Proyecto

```
modelo para detectar hongos/
├── 📄 app_web.py                    # Aplicación web Flask
├── 📄 especies_config.json          # Configuración de especies
├── 📄 Clasificación de Hongos Chilenos.pdf  # Documentación
├── 🗂️ templates/
│   └── index.html                   # Interfaz web completa
└── 🗂️ codigo de entrenamiento/
    ├── 📄 entrenar_4_especies_mejorado.py    # Script principal
    ├── 📄 evaluar_modelo_mejorado.py         # Evaluación y métricas
    ├── 📄 auto_descargar_4_especies.py      # Descarga automática
    ├── 🤖 modelo_hongos_4_especies_mejorado.h5  # Modelo entrenado
    ├── 📊 matriz_confusion_MEJORADO.png     # Resultados finales
    └── 🗂️ hongos_4_especies_chilenas/       # Dataset (839 imágenes)
        ├── agaricus_campestris/
        ├── amanita_muscaria/
        ├── lactarius_deliciosus/
        └── suillus_luteus/
```

---

## ⚙️ Arquitectura Técnica

### 🧠 Modelo de Deep Learning
- **Arquitectura**: CNN con 4 capas convolucionales
- **Input**: Imágenes 224x224 RGB
- **Output**: 4 clases (especies chilenas)
- **Parámetros**: 850,084 parámetros totales

### 🔧 Técnicas Avanzadas Implementadas
- **Data Augmentation**: Rotación 60°, shifts 30%, flips vertical/horizontal
- **Regularización**: Dropout (0.35-0.65), L1/L2, BatchNormalization
- **Class Weights**: Balanceo automático para datos desbalanceados
- **Early Stopping**: Paciencia de 20 épocas
- **Learning Rate Scheduling**: AdamW con lr=0.0005

### 🌐 Aplicación Web
- **Framework**: Flask (Python)
- **Frontend**: Bootstrap 5, JavaScript
- **Características**:
  - Drag & drop de imágenes
  - Análisis en tiempo real
  - Probabilidades por especie
  - Información de seguridad
  - Botón de limpiar (sin recargar)

---

## 📊 Rendimiento del Modelo

### Métricas Globales
- **Precisión Global**: 74.5%
- **Mejora vs Modelo Base**: +29.1%
- **Dataset**: 839 imágenes total

### Rendimiento por Especie
| Especie | Precisión | Recall | F1-Score | Muestras |
|---------|-----------|--------|----------|----------|
| A. campestris | 84.4% | 77.4% | 80.7% | 230 |
| A. muscaria | 87.3% | 69.0% | 77.1% | 229 |
| L. deliciosus | 67.6% | 72.6% | 70.1% | 190 |
| S. luteus | 62.1% | 79.5% | 69.7% | 190 |

---

## 🔄 Sistema Escalable

### Agregar Nueva Especie

1. **Editar configuración**:
```json
// En especies_config.json
"Nueva_especie": {
  "folder_name": "nueva_especie",
  "max_photos": 200,
  "nombre_comun": "Nombre común",
  "toxicidad": "COMESTIBLE/TOXICO",
  "descripcion": "Descripción...",
  "habitat": "Habitat en Chile",
  "activo": true
}
```

2. **Re-entrenar automáticamente**:
```bash
# El modelo se adapta automáticamente al nuevo número de especies
python entrenar_4_especies_mejorado.py
```

---

## 🛠️ Instalación y Dependencias

### Requisitos del Sistema
- Python 3.8+
- TensorFlow 2.x
- Flask
- OpenCV
- Scikit-learn
- Matplotlib, Seaborn

### Instalación de Dependencias
```bash
pip install tensorflow flask opencv-python scikit-learn matplotlib seaborn pillow numpy pandas
```

---

## 📈 Uso de la Aplicación Web

### Flujo de Usuario
1. **📸 Subir Imagen**: Arrastra o selecciona foto de hongo
2. **🔍 Análizar**: Presiona "Analizar Hongo"
3. **📊 Resultados**: Ve la especie identificada + probabilidades
4. **🗑️ Limpiar**: Presiona "Limpiar" para nueva foto
5. **🔄 Repetir**: Sin necesidad de recargar página

### Características de la Interfaz
- **Responsive**: Funciona en móviles y escritorio
- **Visual**: Barras de probabilidad por especie
- **Seguridad**: Alertas claras para especies tóxicas
- **Información**: Detalles de hábitat y características

---

## ⚠️ Advertencias de Seguridad

🚨 **IMPORTANTE**: Este sistema es únicamente para **fines educativos y de investigación**.

- ❌ **NO consumas** hongos identificados por este sistema
- ✅ **SIEMPRE confirma** con un micólogo experto
- ⚠️ **La identificación errónea** puede ser mortal
- 🔬 **Usa solo** para aprendizaje y referencia

---

## 📚 Documentación Adicional

- **PDF Técnico**: `Clasificación de Hongos Chilenos.pdf`
- **Matriz de Confusión**: `codigo de entrenamiento/matriz_confusion_MEJORADO.png`
- **Gráficas de Entrenamiento**: `codigo de entrenamiento/entrenamiento_4_especies_mejorado.png`

---

## 🤝 Contribución

### Para Desarrolladores
1. Fork el proyecto
2. Crea nueva rama para tu función
3. Agrega nuevas especies en `especies_config.json`
4. Re-entrena el modelo
5. Actualiza la documentación
6. Envía pull request

### Datos de Entrenamiento
- **Fuente**: iNaturalist Chile (place_id: 7161)
- **Calidad**: Research grade observations
- **Licencia**: Creative Commons

---

## 📄 Licencia

Proyecto educativo de código abierto. Uso permitido para investigación y aprendizaje.

---

## 👨‍💻 Autor

Desarrollado como proyecto educativo de Machine Learning aplicado a la micología chilena.

**Tecnologías**: TensorFlow, Keras, Flask, Bootstrap, iNaturalist API

---

*Última actualización: Noviembre 2024*