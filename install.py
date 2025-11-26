#!/usr/bin/env python3
"""
Instalación automática del Sistema de Detección de Hongos Chilenos
Verifica dependencias y configura el entorno automáticamente
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description=""):
    """Ejecutar comando y manejar errores"""
    print(f"🔄 {description}")
    try:
        result = subprocess.run(command, shell=True, check=True,
                              capture_output=True, text=True)
        print(f"✅ {description} - Completado")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Error en {description}: {e.stderr}")
        return False

def check_python_version():
    """Verificar versión de Python"""
    version = sys.version_info
    if version.major == 3 and version.minor >= 8:
        print(f"✅ Python {version.major}.{version.minor}.{version.micro} - OK")
        return True
    else:
        print(f"❌ Se requiere Python 3.8+. Actual: {version.major}.{version.minor}.{version.micro}")
        return False

def install_dependencies():
    """Instalar dependencias del requirements.txt"""
    print("\n🔧 INSTALANDO DEPENDENCIAS")
    print("=" * 50)

    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print("❌ No se encontró requirements.txt")
        return False

    # Actualizar pip
    run_command(f"{sys.executable} -m pip install --upgrade pip",
                "Actualizando pip")

    # Instalar dependencias
    success = run_command(f"{sys.executable} -m pip install -r requirements.txt",
                         "Instalando dependencias principales")

    return success

def verify_installation():
    """Verificar que las dependencias se instalaron correctamente"""
    print("\n🔍 VERIFICANDO INSTALACIÓN")
    print("=" * 50)

    required_packages = [
        "tensorflow", "numpy", "opencv-python", "flask",
        "matplotlib", "scikit-learn", "PIL", "pandas"
    ]

    failed_imports = []

    for package in required_packages:
        try:
            if package == "opencv-python":
                import cv2
                print(f"✅ OpenCV: {cv2.__version__}")
            elif package == "PIL":
                from PIL import Image
                print(f"✅ Pillow: {Image.__version__}")
            else:
                module = __import__(package)
                version = getattr(module, '__version__', 'Instalado')
                print(f"✅ {package}: {version}")
        except ImportError:
            print(f"❌ {package}: No instalado")
            failed_imports.append(package)

    return len(failed_imports) == 0

def check_project_structure():
    """Verificar estructura del proyecto"""
    print("\n📁 VERIFICANDO ESTRUCTURA DEL PROYECTO")
    print("=" * 50)

    required_files = [
        "app_web.py",
        "especies_config.json",
        "templates/index.html",
        "codigo de entrenamiento/entrenar_4_especies_mejorado.py",
        "codigo de entrenamiento/modelo_hongos_4_especies_mejorado.h5"
    ]

    all_files_exist = True

    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} - No encontrado")
            all_files_exist = False

    return all_files_exist

def main():
    """Función principal de instalación"""
    print("🍄 INSTALADOR - SISTEMA DE DETECCIÓN DE HONGOS CHILENOS")
    print("=" * 60)
    print("Este script instalará todas las dependencias necesarias")
    print("para ejecutar el sistema de detección de hongos.\n")

    # Verificar Python
    if not check_python_version():
        print("\n❌ Instalación cancelada por versión de Python incompatible")
        return False

    # Verificar estructura del proyecto
    if not check_project_structure():
        print("\n⚠️  Algunos archivos del proyecto no se encontraron")
        print("El sistema podría no funcionar completamente")

    # Instalar dependencias
    if not install_dependencies():
        print("\n❌ Error durante la instalación de dependencias")
        return False

    # Verificar instalación
    if not verify_installation():
        print("\n❌ Algunas dependencias no se instalaron correctamente")
        print("Intenta ejecutar manualmente: pip install -r requirements.txt")
        return False

    # Crear directorio uploads si no existe
    uploads_dir = Path("uploads")
    uploads_dir.mkdir(exist_ok=True)
    print(f"✅ Directorio uploads creado: {uploads_dir.absolute()}")

    print("\n🎉 INSTALACIÓN COMPLETADA EXITOSAMENTE!")
    print("=" * 60)
    print("Para ejecutar la aplicación web:")
    print("  python app_web.py")
    print("\nPara re-entrenar el modelo:")
    print("  cd \"codigo de entrenamiento\"")
    print("  python entrenar_4_especies_mejorado.py")
    print("\nAbre tu navegador en: http://localhost:5000")
    print("\n⚠️  ADVERTENCIA: Este sistema es solo para fines educativos.")
    print("Nunca consumas hongos identificados sin consultar un experto.")

    return True

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n⚠️ Instalación cancelada por el usuario")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error inesperado durante la instalación: {e}")
        sys.exit(1)