"""
Descarga automatica de 4 especies chilenas
Sin confirmaciones interactivas
"""

import requests
import json
import os
import urllib.request
from pathlib import Path
import time
import random

def buscar_hongos_especie(taxon_name, max_photos=150):
    """Buscar hongos de una especie en Chile"""

    print(f"Buscando {taxon_name}...")

    base_url = "https://api.inaturalist.org/v1"
    chile_place_id = 7161

    params = {
        'taxon_name': taxon_name,
        'place_id': chile_place_id,
        'quality_grade': 'research',
        'photos': 'true',
        'per_page': min(100, max_photos),
        'order': 'desc',
        'order_by': 'created_at'
    }

    try:
        session = requests.Session()
        response = session.get(
            f"{base_url}/observations",
            params=params,
            timeout=30
        )
        response.raise_for_status()
        data = response.json()

        observations = data.get('results', [])
        print(f"  Encontradas {len(observations)} observaciones")
        return observations

    except Exception as e:
        print(f"  Error: {e}")
        return []

def descargar_imagen(url, save_path):
    """Descargar imagen"""
    try:
        req = urllib.request.Request(
            url,
            headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
        )

        with urllib.request.urlopen(req, timeout=15) as response:
            with open(save_path, 'wb') as f:
                f.write(response.read())

        return True

    except Exception as e:
        return False

def main():
    """Descarga automatica"""

    print("DESCARGA AUTOMATICA - 4 ESPECIES HONGOS CHILENOS")
    print("=" * 55)

    # Configuracion
    especies_config = {
        'Agaricus campestris': {
            'folder_name': 'agaricus_campestris',
            'max_photos': 150
        },
        'Amanita muscaria': {
            'folder_name': 'amanita_muscaria',
            'max_photos': 150
        },
        'Lactarius deliciosus': {
            'folder_name': 'lactarius_deliciosus',
            'max_photos': 120
        },
        'Suillus luteus': {
            'folder_name': 'suillus_luteus',
            'max_photos': 120
        }
    }

    # Directorio
    output_dir = "hongos_4_especies_chilenas"
    base_path = Path(output_dir)
    base_path.mkdir(exist_ok=True)

    total_descargadas = 0
    estadisticas = {}

    # Procesar cada especie
    for especie, config in especies_config.items():
        print(f"\n--- {especie} ---")

        # Crear directorio
        especie_dir = base_path / config['folder_name']
        especie_dir.mkdir(exist_ok=True)

        # Buscar observaciones
        observations = buscar_hongos_especie(especie, config['max_photos'])

        if not observations:
            estadisticas[especie] = 0
            continue

        # Descargar fotos
        descargadas = 0
        max_fotos = config['max_photos']

        for obs in observations:
            if descargadas >= max_fotos:
                break

            photos = obs.get('photos', [])

            for photo in photos:
                if descargadas >= max_fotos:
                    break

                photo_url = photo.get('url')
                if not photo_url:
                    continue

                # Mejor calidad
                photo_url = photo_url.replace('square', 'medium')

                # Nombre archivo
                photo_id = photo.get('id', f'{obs["id"]}_{descargadas}')
                filename = f"{config['folder_name']}_{photo_id}.jpg"
                save_path = especie_dir / filename

                # Skip if exists
                if save_path.exists():
                    descargadas += 1
                    continue

                # Descargar
                if descargar_imagen(photo_url, save_path):
                    descargadas += 1
                    total_descargadas += 1

                    if descargadas % 25 == 0:
                        print(f"  Progreso: {descargadas}/{max_fotos}")

                    # Pausa
                    time.sleep(random.uniform(1.0, 2.0))

        estadisticas[especie] = descargadas
        print(f"  Completado: {descargadas} fotos")

    # Resumen final
    print(f"\nRESUMEN DE DESCARGA:")
    print(f"Total imagenes: {total_descargadas}")
    for especie, count in estadisticas.items():
        emoji = "OK" if count > 50 else "LOW" if count > 20 else "ERROR"
        print(f"  {emoji} {especie}: {count}")

    # Verificar estructura
    print(f"\nEstructura creada en: {output_dir}/")
    for folder in base_path.iterdir():
        if folder.is_dir():
            count = len(list(folder.glob('*.jpg')))
            print(f"  {folder.name}/: {count} archivos")

    return total_descargadas

if __name__ == "__main__":
    total = main()
    if total > 300:
        print(f"\nDESCARGA EXITOSA: {total} imagenes")
        print("Listo para entrenamiento!")
    else:
        print(f"\nDescarga parcial: {total} imagenes")
        print("Puede continuar con entrenamiento")