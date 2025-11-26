#!/usr/bin/env python3
"""
Script de inicio rápido para el Sistema de Detección de Hongos Chilenos
Verifica el sistema y lanza la aplicación web automáticamente
"""

import subprocess
import sys
import os
import webbrowser
import time
from pathlib import Path

def check_dependencies():
    """Verificar dependencias críticas"""
    critical_packages = ['tensorflow', 'flask', 'numpy', 'cv2', 'PIL']
    missing = []

    for package in critical_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            else:
                __import__(package)
        except ImportError:
            missing.append(package)

    return missing

def check_model_file():
    """Verificar que existe el modelo entrenado"""
    model_path = Path("codigo de entrenamiento/modelo_hongos_4_especies_mejorado.h5")
    return model_path.exists()

def check_species_config():
    """Verificar configuración de especies"""
    config_path = Path("especies_config.json")
    return config_path.exists()

def create_uploads_dir():
    """Crear directorio uploads si no existe"""
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    return uploads_dir.exists()

def start_web_app():
    """Iniciar la aplicación web"""
    print("🚀 Iniciando aplicación web...")

    try:
        # Abrir navegador después de un delay
        def open_browser():
            time.sleep(2)
            webbrowser.open("http://localhost:5000")

        import threading
        browser_thread = threading.Thread(target=open_browser, daemon=True)
        browser_thread.start()

        # Ejecutar Flask app
        subprocess.run([sys.executable, "app_web.py"], check=True)

    except KeyboardInterrupt:
        print("\n🛑 Aplicación detenida por el usuario")
    except Exception as e:
        print(f"❌ Error al ejecutar la aplicación: {e}")

def main():
    """Función principal"""
    print("🍄 SISTEMA DE DETECCIÓN DE HONGOS CHILENOS")
    print("=" * 50)
    print("Verificando sistema...")

    # Verificar dependencias
    missing_deps = check_dependencies()
    if missing_deps:
        print(f"❌ Dependencias faltantes: {', '.join(missing_deps)}")
        print("Ejecuta 'python install.py' para instalar dependencias")
        return False
    print("✅ Dependencias verificadas")

    # Verificar modelo
    if not check_model_file():
        print("❌ Modelo no encontrado en: codigo de entrenamiento/modelo_hongos_4_especies_mejorado.h5")
        print("Ejecuta el entrenamiento o verifica la ruta del archivo")
        return False
    print("✅ Modelo encontrado")

    # Verificar configuración
    if not check_species_config():
        print("❌ Configuración de especies no encontrada: especies_config.json")
        return False
    print("✅ Configuración verificada")

    # Crear directorio uploads
    if not create_uploads_dir():
        print("⚠️  No se pudo crear directorio uploads")
    else:
        print("✅ Directorio uploads listo")

    print("\n🎯 SISTEMA LISTO")
    print("Características:")
    print("  • 4 especies de hongos chilenos")
    print("  • Precisión del modelo: 74.5%")
    print("  • Interfaz web interactiva")
    print("  • Análisis en tiempo real")
    print("\n⚠️  ADVERTENCIA: Solo para fines educativos")
    print("Nunca consumas hongos sin consultar un experto")

    print("\n" + "=" * 50)
    input("Presiona ENTER para iniciar la aplicación web...")

    # Iniciar aplicación
    start_web_app()

    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n👋 ¡Hasta luego!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error inesperado: {e}")
        sys.exit(1)