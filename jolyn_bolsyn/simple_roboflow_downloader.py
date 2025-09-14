#!/usr/bin/env python3
"""
Упрощенный скрипт для загрузки датасетов с Roboflow Universe
Использует указанные пользователем URL датасетов
"""

import os
import requests
import json
from pathlib import Path

def download_roboflow_info():
    """
    Получение информации о датасетах Roboflow
    """
    print("🚗 Интеграция датасетов Roboflow для Jolyn Bolsyn")
    print("=" * 60)
    
    # Указанные пользователем датасеты
    datasets = {
        "rust_scratch": {
            "url": "https://universe.roboflow.com/seva-at1qy/rust-and-scrach",
            "description": "Rust and Scratch Dataset - датасет с изображениями ржавчины и царапин на автомобилях",
            "classes": ["rust", "scratch", "clean"],
            "suitable_for": "Определение повреждений и коррозии"
        },
        "car_damage": {
            "url": "https://universe.roboflow.com/carpro/car-scratch-and-dent", 
            "description": "Car Scratch and Dent Dataset - датасет с царапинами и вмятинами",
            "classes": ["scratch", "dent", "clean"],
            "suitable_for": "Классификация типов повреждений"
        },
        "car_scratch": {
            "url": "https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs",
            "description": "Car Scratch Dataset - специализированный датасет царапин",
            "classes": ["scratch", "clean"],
            "suitable_for": "Бинарная классификация царапин"
        }
    }
    
    print("📋 Найденные датасеты для интеграции:")
    print()
    
    for i, (name, info) in enumerate(datasets.items(), 1):
        print(f"   {i}. {info['description']}")
        print(f"      URL: {info['url']}")
        print(f"      Классы: {', '.join(info['classes'])}")
        print(f"      Применение: {info['suitable_for']}")
        print()
    
    # Создание структуры для интеграции
    data_dir = Path("./data")
    roboflow_dir = data_dir / "roboflow_info"
    roboflow_dir.mkdir(parents=True, exist_ok=True)
    
    # Сохранение информации о датасетах
    datasets_info_path = roboflow_dir / "available_datasets.json"
    with open(datasets_info_path, "w", encoding="utf-8") as f:
        json.dump(datasets, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Информация о датасетах сохранена: {datasets_info_path}")
    
    # Создание инструкций по интеграции
    integration_guide = f"""
# Инструкция по интеграции датасетов Roboflow

## Доступные датасеты:

### 1. Rust and Scratch Dataset
- **URL**: https://universe.roboflow.com/seva-at1qy/rust-and-scrach
- **Описание**: Датасет с изображениями ржавчины и царапин на автомобилях
- **Классы**: rust, scratch, clean
- **Применение**: Идеально подходит для определения коррозии и поверхностных повреждений

### 2. Car Scratch and Dent Dataset  
- **URL**: https://universe.roboflow.com/carpro/car-scratch-and-dent
- **Описание**: Профессиональный датасет с царапинами и вмятинами
- **Классы**: scratch, dent, clean
- **Применение**: Классификация различных типов механических повреждений

### 3. Car Scratch Dataset
- **URL**: https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs
- **Описание**: Специализированный датасет для детекции царапин
- **Классы**: scratch, clean
- **Применение**: Бинарная классификация наличия царапин

## Способы интеграции:

### Вариант 1: Автоматическая загрузка (требует API ключ)
```bash
# Установите API ключ
set ROBOFLOW_API_KEY=your_api_key_here

# Запустите загрузку
python data/download_datasets.py
```

### Вариант 2: Ручная загрузка
1. Перейдите по ссылкам выше
2. Скачайте датасеты в формате YOLO или COCO
3. Разместите изображения в структуре:
   ```
   data/roboflow_datasets/
   ├── rust_scratch/
   ├── car_damage/
   └── car_scratch/
   ```

### Вариант 3: Использование Roboflow Python SDK
```bash
pip install roboflow
```

```python
from roboflow import Roboflow
rf = Roboflow(api_key="YOUR_API_KEY")

# Загрузка датасетов
project1 = rf.workspace("seva-at1qy").project("rust-and-scrach")
dataset1 = project1.version(1).download("yolov8")

project2 = rf.workspace("carpro").project("car-scratch-and-dent")
dataset2 = project2.version(1).download("yolov8")

project3 = rf.workspace("project-kmnth").project("car-scratch-xgxzs")
dataset3 = project3.version(1).download("yolov8")
```

## Интеграция с моделью Jolyn Bolsyn:

Датасеты будут автоматически преобразованы в структуру:
- **clean_intact**: изображения из класса "clean"
- **clean_damaged**: изображения из классов "scratch", "dent" (чистые но поврежденные)
- **dirty_intact**: чистые изображения с добавленной "грязью"
- **dirty_damaged**: изображения из класса "rust" (грязные и поврежденные)

## Следующие шаги:

1. Получите API ключ на https://roboflow.com
2. Запустите: `python data/download_datasets.py`
3. Или используйте ручную загрузку по инструкции выше
4. Запустите обучение: `python train_model.py`
"""
    
    guide_path = roboflow_dir / "integration_guide.md"
    with open(guide_path, "w", encoding="utf-8") as f:
        f.write(integration_guide)
    
    print(f"📖 Руководство по интеграции создано: {guide_path}")
    
    # Проверка API ключа
    api_key = os.getenv('ROBOFLOW_API_KEY')
    if api_key:
        print(f"\n🔑 Найден API ключ Roboflow: {api_key[:10]}...")
        print("✅ Готов к автоматической загрузке датасетов")
    else:
        print("\n⚠️  API ключ Roboflow не найден")
        print("💡 Для автоматической загрузки установите:")
        print("   set ROBOFLOW_API_KEY=your_api_key_here")
    
    print("\n" + "=" * 60)
    print("✅ ИНТЕГРАЦИЯ ПОДГОТОВЛЕНА")
    print("=" * 60)
    
    print("\n🎯 Следующие шаги:")
    print("   1. Получите API ключ на https://roboflow.com (опционально)")
    print("   2. Изучите руководство: data/roboflow_info/integration_guide.md")
    print("   3. Запустите загрузку: python data/download_datasets.py")
    print("   4. Или загрузите датасеты вручную по ссылкам выше")
    print("   5. Запустите обучение: python train_model.py")
    
    return datasets

if __name__ == "__main__":
    try:
        datasets = download_roboflow_info()
        print("\n🎉 Подготовка к интеграции завершена успешно!")
    except Exception as e:
        print(f"\n❌ Ошибка: {e}")