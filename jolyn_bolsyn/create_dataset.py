#!/usr/bin/env python3
"""
Упрощенный скрипт создания датасета для обучения модели
"""

import os
import json
import random
from PIL import Image, ImageDraw
import numpy as np

def create_directories():
    """Создание структуры директорий"""
    dirs = [
        'data/train/clean_intact',
        'data/train/clean_damaged', 
        'data/train/dirty_intact',
        'data/train/dirty_damaged',
        'data/val/clean_intact',
        'data/val/clean_damaged',
        'data/val/dirty_intact', 
        'data/val/dirty_damaged',
        'data/test/clean_intact',
        'data/test/clean_damaged',
        'data/test/dirty_intact',
        'data/test/dirty_damaged',
        'data/annotations',
        'models',
        'logs',
        'results'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    
    print("✅ Структура директорий создана")

def generate_car_image(cleanliness, damage, size=(224, 224)):
    """Генерация синтетического изображения автомобиля"""
    # Создание базового изображения
    img = Image.new('RGB', size, color=(128, 128, 128))
    draw = ImageDraw.Draw(img)
    
    # Рисование "автомобиля"
    car_color = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
    
    # Кузов
    draw.rectangle([30, 80, 190, 180], fill=car_color, outline=(0, 0, 0))
    
    # Окна
    draw.rectangle([50, 90, 170, 130], fill=(200, 220, 240), outline=(0, 0, 0))
    
    # Колеса
    draw.ellipse([45, 155, 75, 185], fill=(40, 40, 40), outline=(0, 0, 0))
    draw.ellipse([145, 155, 175, 185], fill=(40, 40, 40), outline=(0, 0, 0))
    
    # Применение эффектов
    if cleanliness == 'dirty':
        # Добавление грязи
        for _ in range(random.randint(10, 20)):
            x = random.randint(30, 190)
            y = random.randint(80, 180)
            r = random.randint(2, 8)
            dirt_color = (random.randint(20, 80), random.randint(20, 60), random.randint(10, 40))
            draw.ellipse([x-r, y-r, x+r, y+r], fill=dirt_color)
    
    if damage == 'damaged':
        # Добавление царапин
        for _ in range(random.randint(3, 7)):
            x1, y1 = random.randint(30, 190), random.randint(80, 180)
            x2, y2 = x1 + random.randint(-20, 20), y1 + random.randint(-10, 10)
            draw.line([x1, y1, x2, y2], fill=(0, 0, 0), width=random.randint(1, 3))
    
    return img

def create_dataset(num_samples=1000):
    """Создание синтетического датасета"""
    print(f"🎨 Создание датасета с {num_samples} изображениями...")
    
    # Распределение по разбиениям
    train_samples = int(num_samples * 0.7)
    val_samples = int(num_samples * 0.2) 
    test_samples = num_samples - train_samples - val_samples
    
    splits = [
        ('train', train_samples),
        ('val', val_samples),
        ('test', test_samples)
    ]
    
    annotations = []
    
    for split_name, samples in splits:
        print(f"Создание {split_name}: {samples} изображений")
        
        for i in range(samples):
            # Определение класса
            class_idx = i % 4
            conditions = [
                ('clean', 'intact'),
                ('clean', 'damaged'),
                ('dirty', 'intact'), 
                ('dirty', 'damaged')
            ]
            
            cleanliness, damage = conditions[class_idx]
            folder = f"{cleanliness}_{damage}"
            
            # Генерация изображения
            img = generate_car_image(cleanliness, damage)
            
            # Сохранение
            filename = f"car_{split_name}_{i:05d}.jpg"
            img_path = f"data/{split_name}/{folder}/{filename}"
            img.save(img_path)
            
            # Аннотация
            annotation = {
                'filename': filename,
                'image_path': img_path,
                'cleanliness': cleanliness,
                'damage': damage,
                'cleanliness_label': 0 if cleanliness == 'clean' else 1,
                'damage_label': 0 if damage == 'intact' else 1,
                'split': split_name,
                'width': 224,
                'height': 224
            }
            
            annotations.append(annotation)
    
    # Сохранение аннотаций
    with open('data/annotations/dataset_annotations.json', 'w') as f:
        json.dump(annotations, f, indent=2)
    
    # Создание CSV версии для совместимости
    import csv
    with open('data/annotations/dataset_annotations.csv', 'w', newline='') as f:
        if annotations:
            writer = csv.DictWriter(f, fieldnames=annotations[0].keys())
            writer.writeheader()
            writer.writerows(annotations)
    
    print(f"✅ Датасет создан: {num_samples} изображений")
    return annotations

def create_config():
    """Создание конфигурационного файла"""
    config = {
        'dataset': {
            'name': 'car_condition_synthetic',
            'version': '1.0',
            'description': 'Synthetic car condition dataset'
        },
        'classes': {
            'cleanliness': {'0': 'clean', '1': 'dirty'},
            'damage': {'0': 'intact', '1': 'damaged'}
        },
        'paths': {
            'train': 'data/train',
            'val': 'data/val', 
            'test': 'data/test',
            'annotations': 'data/annotations'
        },
        'preprocessing': {
            'image_size': [224, 224],
            'normalization': {
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225]
            }
        }
    }
    
    with open('data/data_config.json', 'w') as f:
        json.dump(config, f, indent=2)
    
    print("✅ Конфигурация создана")
    return config

def validate_dataset():
    """Валидация датасета"""
    print("🔍 Валидация датасета...")
    
    try:
        with open('data/annotations/dataset_annotations.json', 'r') as f:
            annotations = json.load(f)
        
        print(f"Всего изображений: {len(annotations)}")
        
        # Статистика по разбиениям
        splits = {}
        for ann in annotations:
            split = ann['split']
            splits[split] = splits.get(split, 0) + 1
        
        print("Распределение по разбиениям:")
        for split, count in splits.items():
            print(f"  {split}: {count}")
        
        # Статистика по классам
        cleanliness_stats = {}
        damage_stats = {}
        
        for ann in annotations:
            clean = ann['cleanliness']
            damage = ann['damage']
            cleanliness_stats[clean] = cleanliness_stats.get(clean, 0) + 1
            damage_stats[damage] = damage_stats.get(damage, 0) + 1
        
        print("Распределение по чистоте:")
        for cls, count in cleanliness_stats.items():
            print(f"  {cls}: {count}")
        
        print("Распределение по повреждениям:")
        for cls, count in damage_stats.items():
            print(f"  {cls}: {count}")
        
        # Проверка файлов
        missing_files = 0
        for ann in annotations:
            if not os.path.exists(ann['image_path']):
                missing_files += 1
        
        if missing_files == 0:
            print("✅ Все файлы найдены")
            return True
        else:
            print(f"❌ Отсутствует {missing_files} файлов")
            return False
            
    except Exception as e:
        print(f"❌ Ошибка валидации: {e}")
        return False

def main():
    """Основная функция"""
    print("🚗 Создание датасета для Jolyn Bolsyn")
    print("="*50)
    
    # Создание структуры
    create_directories()
    
    # Создание датасета
    annotations = create_dataset(num_samples=1000)
    
    # Создание конфигурации
    config = create_config()
    
    # Валидация
    is_valid = validate_dataset()
    
    print("\n" + "="*50)
    if is_valid:
        print("✅ ДАТАСЕТ ГОТОВ")
        print("🚀 Следующий шаг: python ml_model/train_simple.py")
    else:
        print("❌ ОШИБКИ В ДАТАСЕТЕ")
    
    return is_valid

if __name__ == "__main__":
    main()