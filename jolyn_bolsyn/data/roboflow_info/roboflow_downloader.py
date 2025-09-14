#!/usr/bin/env python3
"""
Скрипт для загрузки датасетов Roboflow для проекта Jolyn Bolsyn
Использует указанные пользователем URL датасетов
"""

import os
import sys
from pathlib import Path

def main():
    print("🚗 Загрузчик датасетов Roboflow для Jolyn Bolsyn")
    print("=" * 60)
    
    # Проверка наличия roboflow
    try:
        from roboflow import Roboflow
        print("✅ Roboflow SDK найден")
    except ImportError:
        print("❌ Roboflow SDK не найден")
        print("💡 Установите: pip install roboflow")
        return False
    
    # Используем предоставленный API ключ
    api_key = "Avx3kjOXZvqSL8o0vqf0"
    print(f"✅ Используем API ключ: {api_key[:8]}...")
    
    print(f"🔑 API ключ найден: {api_key[:10]}...")
    
    # Инициализация Roboflow с предоставленным ключом
    try:
        rf = Roboflow(api_key=api_key)
        print("✅ Roboflow инициализирован с предоставленным API ключом!")
    except Exception as e:
        print(f"❌ Ошибка инициализации Roboflow: {e}")
        return False
    
    # Создание папок для датасетов
    base_dir = Path("../roboflow_datasets")
    base_dir.mkdir(parents=True, exist_ok=True)
    
    # Датасеты для загрузки
    datasets = [
        {
            "name": "rust_scratch",
            "workspace": "seva-at1qy",
            "project": "rust-and-scrach",
            "version": 1,
            "description": "Rust and Scratch Dataset"
        },
        {
            "name": "car_damage",
            "workspace": "carpro",
            "project": "car-scratch-and-dent",
            "version": 1,
            "description": "Car Scratch and Dent Dataset"
        },
        {
            "name": "car_scratch",
            "workspace": "project-kmnth",
            "project": "car-scratch-xgxzs",
            "version": 1,
            "description": "Car Scratch Dataset"
        }
    ]
    
    success_count = 0
    
    for dataset_info in datasets:
        print(f"\n📥 Загружаем {dataset_info['description']}...")
        
        try:
            # Получение проекта
            project = rf.workspace(dataset_info['workspace']).project(dataset_info['project'])
            
            # Загрузка датасета
            dataset_path = base_dir / dataset_info['name']
            dataset = project.version(dataset_info['version']).download(
                "yolov8", 
                location=str(dataset_path)
            )
            
            print(f"✅ {dataset_info['description']} загружен в {dataset_path}")
            success_count += 1
            
        except Exception as e:
            print(f"❌ Ошибка загрузки {dataset_info['description']}: {e}")
            continue
    
    print("\n" + "=" * 60)
    print(f"📊 РЕЗУЛЬТАТ ЗАГРУЗКИ")
    print("=" * 60)
    print(f"✅ Успешно загружено: {success_count}/{len(datasets)} датасетов")
    
    if success_count > 0:
        print("\n🎯 Следующие шаги:")
        print("   1. Проверьте загруженные данные в data/roboflow_datasets/")
        print("   2. Запустите интеграцию: python data/download_datasets.py")
        print("   3. Обучите модель: python train_model.py")
        print("   4. Запустите веб-приложение: cd web_app && uvicorn app:app --reload")
    
    return success_count > 0

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n🎉 Загрузка завершена успешно!")
            sys.exit(0)
        else:
            print("\n💥 Загрузка завершена с ошибками")
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n⏹️  Загрузка прервана пользователем")
        sys.exit(1)
    except Exception as e:
        print(f"\n💥 Критическая ошибка: {e}")
        sys.exit(1)