#!/usr/bin/env python3
"""
Быстрый скрипт для загрузки датасетов с Roboflow Universe
Использует указанные пользователем URL датасетов
"""

import os
import sys
from pathlib import Path

# Добавляем путь к модулю data
sys.path.append(str(Path(__file__).parent / "data"))

from download_datasets import RoboflowDatasetDownloader

def main():
    """
    Основная функция для загрузки указанных датасетов
    """
    print("🚗 Загрузка датасетов Roboflow для Jolyn Bolsyn")
    print("=" * 60)
    
    # Указанные пользователем датасеты
    target_datasets = [
        "https://universe.roboflow.com/seva-at1qy/rust-and-scrach",
        "https://universe.roboflow.com/carpro/car-scratch-and-dent", 
        "https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs"
    ]
    
    print("📋 Целевые датасеты:")
    for i, url in enumerate(target_datasets, 1):
        print(f"   {i}. {url}")
    
    # Проверка API ключа
    api_key = os.getenv('ROBOFLOW_API_KEY')
    if api_key:
        print(f"\n🔑 Найден API ключ Roboflow: {api_key[:10]}...")
    else:
        print("\n⚠️  API ключ Roboflow не найден")
        print("💡 Для лучших результатов установите переменную окружения:")
        print("   set ROBOFLOW_API_KEY=your_api_key_here")
        print("\n🔄 Попробуем загрузить как публичные датасеты...")
    
    # Инициализация загрузчика
    data_dir = Path("./data")
    downloader = RoboflowDatasetDownloader(data_dir=data_dir, api_key=api_key)
    
    print(f"\n📁 Рабочая директория: {data_dir.absolute()}")
    
    # Загрузка датасетов
    print("\n🌐 Начинаем загрузку датасетов...")
    downloaded_datasets = downloader.download_real_datasets()
    
    # Результаты
    print("\n" + "=" * 60)
    if downloaded_datasets:
        print(f"✅ УСПЕШНО ЗАГРУЖЕНО: {len(downloaded_datasets)} датасетов")
        print("\n📊 Загруженные датасеты:")
        for dataset in downloaded_datasets:
            print(f"   • {dataset['name']}: {dataset['info']['description']}")
            print(f"     Путь: {dataset['path']}")
        
        print("\n🎯 Следующие шаги:")
        print("   1. Проверьте загруженные данные в папке data/roboflow_datasets/")
        print("   2. Запустите обучение: python train_model.py")
        print("   3. Или создайте дополнительные синтетические данные: python data/download_datasets.py")
        
    else:
        print("❌ НЕ УДАЛОСЬ ЗАГРУЗИТЬ ДАТАСЕТЫ")
        print("\n🔧 Возможные решения:")
        print("   1. Получите API ключ на https://roboflow.com")
        print("   2. Установите переменную окружения ROBOFLOW_API_KEY")
        print("   3. Проверьте интернет соединение")
        print("   4. Убедитесь что датасеты публично доступны")
        
        print("\n🎨 Альтернатива - создание синтетических данных:")
        print("   python data/download_datasets.py")
    
    print("=" * 60)
    return downloaded_datasets

if __name__ == "__main__":
    try:
        datasets = main()
        if datasets:
            print("\n🎉 Загрузка завершена успешно!")
        else:
            print("\n⚠️  Загрузка завершена с предупреждениями")
    except KeyboardInterrupt:
        print("\n\n⏹️  Загрузка прервана пользователем")
    except Exception as e:
        print(f"\n\n❌ Ошибка: {e}")
        print("\n🐛 Для отладки запустите с флагом -v или проверьте логи")