"""
Interfaz Web para el Detector de Hongos Chilenos
Permite subir fotos y obtener predicciones en tiempo real
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
from werkzeug.utils import secure_filename
import base64
import io

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

# Crear directorio de uploads
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Cargar modelo global
modelo = None
especies = ["agaricus_campestris", "amanita_muscaria", "lactarius_deliciosus", "suillus_luteus"]
especies_info = {
    "agaricus_campestris": {
        "nombre_comun": "Champinon silvestre",
        "descripcion": "Hongo comestible con sombrero blanco-cremoso y laminillas rosadas",
        "habitat": "Praderas y pastizales de Chile",
        "toxicidad": "COMESTIBLE",
        "color_seguridad": "success"
    },
    "amanita_muscaria": {
        "nombre_comun": "Matamoscas",
        "descripcion": "Hongo iconico rojo con puntos blancos, altamente toxico",
        "habitat": "Bosques de pino y eucalipto en Chile",
        "toxicidad": "TOXICO - PELIGROSO",
        "color_seguridad": "danger"
    },
    "lactarius_deliciosus": {
        "nombre_comun": "Niscalo",
        "descripcion": "Hongo comestible naranja con latex dulce caracteristico",
        "habitat": "Bosques de pino en Chile",
        "toxicidad": "COMESTIBLE",
        "color_seguridad": "success"
    },
    "suillus_luteus": {
        "nombre_comun": "Hongo del pino",
        "descripcion": "Hongo comestible amarillo-marron con superficie viscosa",
        "habitat": "Bajo pinos en Chile",
        "toxicidad": "COMESTIBLE",
        "color_seguridad": "success"
    }
}

def cargar_modelo():
    """Cargar modelo de hongos"""
    global modelo
    try:
        modelo = tf.keras.models.load_model("codigo de entrenamiento/modelo_hongos_4_especies_mejorado.h5")
        print("Modelo cargado exitosamente!")
        return True
    except Exception as e:
        print(f"Error cargando modelo: {e}")
        return False

def procesar_imagen(archivo_imagen):
    """Procesar imagen para el modelo"""
    try:
        # Leer imagen
        imagen = Image.open(archivo_imagen)

        # Convertir a RGB si es necesario
        if imagen.mode != 'RGB':
            imagen = imagen.convert('RGB')

        # Convertir a numpy array
        imagen_np = np.array(imagen)

        # Redimensionar a 224x224
        imagen_resize = cv2.resize(imagen_np, (224, 224))

        # Normalizar
        imagen_norm = imagen_resize.astype(np.float32) / 255.0

        # Agregar dimension batch
        imagen_batch = np.expand_dims(imagen_norm, axis=0)

        return imagen_batch

    except Exception as e:
        print(f"Error procesando imagen: {e}")
        return None

def predecir_hongo(archivo_imagen):
    """Hacer predicción de la imagen"""
    global modelo

    if modelo is None:
        return {"error": "Modelo no cargado"}

    # Procesar imagen
    imagen_procesada = procesar_imagen(archivo_imagen)
    if imagen_procesada is None:
        return {"error": "Error procesando imagen"}

    try:
        # Hacer predicción
        predicciones = modelo.predict(imagen_procesada, verbose=0)
        probabilidades = predicciones[0]

        # Obtener resultados
        indice_predicho = np.argmax(probabilidades)
        especie_predicha = especies[indice_predicho]
        confianza = float(probabilidades[indice_predicho])

        # Información de la especie
        info_especie = especies_info[especie_predicha]

        resultado = {
            "especie": especie_predicha,
            "nombre_comun": info_especie["nombre_comun"],
            "confianza": confianza,
            "descripcion": info_especie["descripcion"],
            "habitat": info_especie["habitat"],
            "toxicidad": info_especie["toxicidad"],
            "color_seguridad": info_especie["color_seguridad"],
            "probabilidades": {
                "agaricus_campestris": float(probabilidades[0]),
                "amanita_muscaria": float(probabilidades[1]),
                "lactarius_deliciosus": float(probabilidades[2]),
                "suillus_luteus": float(probabilidades[3])
            }
        }

        return resultado

    except Exception as e:
        return {"error": f"Error en predicción: {str(e)}"}

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/predecir', methods=['POST'])
def predecir():
    """Endpoint para predicciones"""
    print(f"Recibida petición de predicción")
    print(f"Files en request: {list(request.files.keys())}")

    if 'imagen' not in request.files:
        print("Error: No se encontró 'imagen' en request.files")
        return jsonify({"error": "No se encontró imagen"})

    archivo = request.files['imagen']
    print(f"Archivo recibido: {archivo.filename}, tipo: {archivo.content_type}")

    if archivo.filename == '':
        print("Error: Nombre de archivo vacío")
        return jsonify({"error": "No se seleccionó archivo"})

    if archivo:
        try:
            print(f"Procesando archivo: {archivo.filename}")
            # Hacer predicción
            resultado = predecir_hongo(archivo)
            print(f"Predicción exitosa: {resultado.get('especie', 'N/A')}")
            return jsonify(resultado)

        except Exception as e:
            print(f"Error durante predicción: {str(e)}")
            return jsonify({"error": f"Error procesando archivo: {str(e)}"})

    print("Error: Archivo inválido")
    return jsonify({"error": "Archivo inválido"})

@app.route('/info')
def info():
    """Información sobre las especies"""
    return jsonify(especies_info)

if __name__ == '__main__':
    print("Iniciando aplicación web...")

    # Cargar modelo
    if cargar_modelo():
        print("Abriendo aplicación en: http://localhost:5000")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("No se pudo cargar el modelo. Verifica que existe 'codigo de entrenamiento/modelo_hongos_4_especies_mejorado.h5'")