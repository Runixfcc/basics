#!/usr/bin/env python3
"""
Создание расширенного датасета для повышения точности модели
Для системы определения состояния автомобилей Jolyn Bolsyn
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import pandas as pd
from tqdm import tqdm
import random
import json
from pathlib import Path

class EnhancedDatasetGenerator:
    """Генератор расширенного датасета с улучшенными изображениями"""
    
    def __init__(self, data_dir="./data"):
        self.data_dir = Path(data_dir)
        self.setup_directories()
        
    def setup_directories(self):
        """Создание структуры директорий"""
        directories = [
            "train", "val", "test", "annotations", "augmented"
        ]
        
        for directory in directories:
            (self.data_dir / directory).mkdir(parents=True, exist_ok=True)
            
    def generate_car_image(self, width=224, height=224, condition="clean_intact"):
        """Генерация реалистичного изображения автомобиля"""
        # Создание базового изображения автомобиля
        img = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Определение цветов в зависимости от состояния
        if "clean" in condition:
            base_color = [random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)]
        else:  # dirty
            base_color = [random.randint(50, 150), random.randint(50, 150), random.randint(50, 150)]
            
        # Рисование основной формы автомобиля
        cv2.rectangle(img, (20, 80), (width-20, height-40), base_color, -1)
        cv2.rectangle(img, (40, 60), (width-40, 100), base_color, -1)
        
        # Добавление колес
        cv2.circle(img, (60, height-30), 20, [30, 30, 30], -1)
        cv2.circle(img, (width-60, height-30), 20, [30, 30, 30], -1)
        
        # Добавление окон
        cv2.rectangle(img, (50, 65), (width-50, 95), [150, 200, 255], -1)
        
        # Добавление повреждений если нужно
        if "damaged" in condition:
            # Царапины
            for _ in range(random.randint(3, 8)):
                x1, y1 = random.randint(20, width-20), random.randint(80, height-40)
                x2, y2 = x1 + random.randint(-30, 30), y1 + random.randint(-10, 10)
                cv2.line(img, (x1, y1), (x2, y2), [0, 0, 0], random.randint(1, 3))
                
            # Вмятины (темные пятна)
            for _ in range(random.randint(1, 3)):
                center = (random.randint(30, width-30), random.randint(90, height-50))
                radius = random.randint(5, 15)
                cv2.circle(img, center, radius, [max(0, c-50) for c in base_color], -1)
                
        # Добавление грязи если нужно
        if "dirty" in condition:
            # Грязные пятна
            for _ in range(random.randint(10, 20)):
                center = (random.randint(0, width), random.randint(0, height))
                radius = random.randint(3, 12)
                dirt_color = [random.randint(20, 80), random.randint(15, 60), random.randint(10, 50)]
                cv2.circle(img, center, radius, dirt_color, -1)
                
        return img
        
    def apply_augmentations(self, img):
        """Применение аугментаций для увеличения разнообразия"""
        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # Случайные аугментации
        augmentations = [
            lambda x: ImageEnhance.Brightness(x).enhance(random.uniform(0.7, 1.3)),
            lambda x: ImageEnhance.Contrast(x).enhance(random.uniform(0.8, 1.2)),
            lambda x: ImageEnhance.Color(x).enhance(random.uniform(0.8, 1.2)),
            lambda x: x.filter(ImageFilter.GaussianBlur(radius=random.uniform(0, 0.5))),
            lambda x: x.rotate(random.uniform(-5, 5), expand=False, fillcolor=(128, 128, 128))
        ]
        
        # Применение случайных аугментаций
        for aug in random.sample(augmentations, random.randint(1, 3)):
            pil_img = aug(pil_img)
            
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        
    def create_enhanced_dataset(self, num_samples=5000):
        """Создание расширенного датасета"""
        print(f"🚗 Создание расширенного датасета с {num_samples} изображениями...")
        
        # Распределение по классам и разбиениям
        conditions = ["clean_intact", "clean_damaged", "dirty_intact", "dirty_damaged"]
        splits = {
            "train": int(num_samples * 0.7),
            "val": int(num_samples * 0.2),
            "test": int(num_samples * 0.1)
        }
        
        annotations = []
        
        for split_name, split_size in splits.items():
            print(f"Создание {split_name} набора: {split_size} изображений")
            
            split_dir = self.data_dir / split_name
            
            for i in tqdm(range(split_size), desc=f"Генерация {split_name}"):
                # Выбор случайного условия
                condition = random.choice(conditions)
                
                # Определение меток
                cleanliness = "clean" if "clean" in condition else "dirty"
                damage = "intact" if "intact" in condition else "damaged"
                cleanliness_label = 0 if cleanliness == "clean" else 1
                damage_label = 0 if damage == "intact" else 1
                
                # Генерация изображения
                img = self.generate_car_image(condition=condition)
                
                # Применение аугментаций
                if random.random() > 0.3:  # 70% изображений с аугментациями
                    img = self.apply_augmentations(img)
                    
                # Сохранение изображения
                filename = f"car_{split_name}_{i:05d}.jpg"
                filepath = split_dir / filename
                cv2.imwrite(str(filepath), img)
                
                # Добавление аннотации
                annotations.append({
                    'filename': filename,
                    'cleanliness': cleanliness,
                    'damage': damage,
                    'cleanliness_label': cleanliness_label,
                    'damage_label': damage_label,
                    'split': split_name,
                    'width': 224,
                    'height': 224
                })
                
        # Сохранение аннотаций
        df = pd.DataFrame(annotations)
        annotations_path = self.data_dir / "annotations" / "enhanced_dataset_annotations.csv"
        df.to_csv(annotations_path, index=False)
        
        print(f"✅ Датасет создан успешно!")
        print(f"📊 Статистика:")
        print(f"   Общее количество: {len(annotations)}")
        print(f"   Train: {len(df[df['split'] == 'train'])}")
        print(f"   Val: {len(df[df['split'] == 'val'])}")
        print(f"   Test: {len(df[df['split'] == 'test'])}")
        print(f"📁 Аннотации сохранены: {annotations_path}")
        
        return annotations_path
        
    def create_metadata(self):
        """Создание метаданных датасета"""
        metadata = {
            "dataset_name": "Enhanced Car Condition Dataset",
            "version": "2.0",
            "description": "Расширенный датасет для определения состояния автомобилей",
            "classes": {
                "cleanliness": {"0": "clean", "1": "dirty"},
                "damage": {"0": "intact", "1": "damaged"}
            },
            "augmentations": [
                "brightness_adjustment",
                "contrast_enhancement", 
                "color_saturation",
                "gaussian_blur",
                "rotation"
            ],
            "image_size": [224, 224],
            "created_by": "EnhancedDatasetGenerator"
        }
        
        metadata_path = self.data_dir / "annotations" / "metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
            
        print(f"📋 Метаданные сохранены: {metadata_path}")
        
def main():
    """Основная функция"""
    print("🚀 Генерация расширенного датасета для повышения точности")
    print("="*60)
    
    generator = EnhancedDatasetGenerator()
    
    # Создание расширенного датасета
    annotations_path = generator.create_enhanced_dataset(num_samples=5000)
    
    # Создание метаданных
    generator.create_metadata()
    
    print("\n" + "="*60)
    print("✅ РАСШИРЕННЫЙ ДАТАСЕТ СОЗДАН")
    print("="*60)
    print(f"📁 Данные: ./data/")
    print(f"📊 Аннотации: {annotations_path}")
    print("\n🚀 Следующий шаг: запуск обучения с новыми данными")
    print("   python train_enhanced_model.py")
    
if __name__ == "__main__":
    main()