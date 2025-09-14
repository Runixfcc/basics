#!/usr/bin/env python3
"""
Скрипт для загрузки реальных датасетов с Roboflow Universe
Для обучения модели определения состояния автомобилей
"""

import os
import requests
import zipfile
import json
import shutil
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import pandas as pd
from tqdm import tqdm
import yaml

class RoboflowDatasetDownloader:
    """Загрузчик датасетов с Roboflow Universe"""
    
    def __init__(self, data_dir="./", api_key=None):
        self.data_dir = Path(data_dir)
        self.api_key = api_key
        self.datasets_info = {
            "rust_scratch": {
                "url": "https://universe.roboflow.com/seva-at1qy/rust-and-scrach",
                "description": "Rust and Scratch Dataset",
                "classes": ["rust", "scratch", "clean"]
            },
            "car_damage": {
                "url": "https://universe.roboflow.com/carpro/car-scratch-and-dent", 
                "description": "Car Scratch and Dent Dataset",
                "classes": ["scratch", "dent", "clean"]
            },
            "car_scratch": {
                "url": "https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs",
                "description": "Car Scratch Dataset",
                "classes": ["scratch", "clean"]
            }
        }
        
        # Создание структуры директорий
        self.setup_directories()
    
    def setup_directories(self):
        """Создание структуры директорий для данных"""
        directories = [
            "raw",
            "processed", 
            "train",
            "val",
            "test",
            "annotations",
            "metadata"
        ]
        
        for directory in directories:
            (self.data_dir / directory).mkdir(parents=True, exist_ok=True)
        
        print(f"✅ Структура директорий создана в {self.data_dir}")
    
    def create_synthetic_dataset(self, num_samples=2000):
        """Создание расширенного синтетического датасета для обучения"""
        print("🎨 Создание расширенного синтетического датасета...")
        
        # Создание более реалистичных изображений автомобилей
        train_dir = self.data_dir / "train"
        val_dir = self.data_dir / "val"
        test_dir = self.data_dir / "test"
        
        for split_dir in [train_dir, val_dir, test_dir]:
            for condition in ["clean_intact", "clean_damaged", "dirty_intact", "dirty_damaged"]:
                (split_dir / condition).mkdir(parents=True, exist_ok=True)
        
        # Распределение данных: 70% train, 20% val, 10% test
        train_samples = int(num_samples * 0.7)
        val_samples = int(num_samples * 0.2)
        test_samples = num_samples - train_samples - val_samples
        
        splits = [
            ("train", train_samples, train_dir),
            ("val", val_samples, val_dir),
            ("test", test_samples, test_dir)
        ]
        
        annotations = []
        
        for split_name, samples, split_dir in splits:
            print(f"Создание {split_name} набора: {samples} изображений")
            
            for i in tqdm(range(samples), desc=f"Генерация {split_name}"):
                # Определение класса изображения
                class_idx = i % 4
                conditions = [
                    ("clean", "intact", "clean_intact"),
                    ("clean", "damaged", "clean_damaged"), 
                    ("dirty", "intact", "dirty_intact"),
                    ("dirty", "damaged", "dirty_damaged")
                ]
                
                cleanliness, damage, folder = conditions[class_idx]
                
                # Создание более реалистичного изображения
                img = self.generate_realistic_car_image(cleanliness, damage)
                
                # Сохранение изображения
                img_name = f"car_{split_name}_{i:05d}.jpg"
                img_path = split_dir / folder / img_name
                
                cv2.imwrite(str(img_path), img)
                
                # Создание аннотации
                annotation = {
                    "image_path": str(img_path.relative_to(self.data_dir)),
                    "filename": img_name,
                    "cleanliness": cleanliness,
                    "damage": damage,
                    "cleanliness_label": 0 if cleanliness == "clean" else 1,
                    "damage_label": 0 if damage == "intact" else 1,
                    "split": split_name,
                    "width": img.shape[1],
                    "height": img.shape[0]
                }
                
                annotations.append(annotation)
        
        # Сохранение аннотаций
        annotations_df = pd.DataFrame(annotations)
        annotations_df.to_csv(self.data_dir / "annotations" / "dataset_annotations.csv", index=False)
        
        # Сохранение метаданных
        metadata = {
            "dataset_name": "Synthetic Car Condition Dataset",
            "total_samples": num_samples,
            "classes": {
                "cleanliness": ["clean", "dirty"],
                "damage": ["intact", "damaged"]
            },
            "splits": {
                "train": train_samples,
                "val": val_samples, 
                "test": test_samples
            },
            "image_size": [224, 224, 3],
            "created_by": "Jolyn Bolsyn Dataset Generator"
        }
        
        with open(self.data_dir / "metadata" / "dataset_info.json", "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Синтетический датасет создан: {num_samples} изображений")
        print(f"📊 Распределение: Train={train_samples}, Val={val_samples}, Test={test_samples}")
        
        return annotations_df
    
    def generate_realistic_car_image(self, cleanliness, damage, size=(224, 224)):
        """Генерация более реалистичного изображения автомобиля"""
        # Базовое изображение автомобиля (имитация)
        img = np.ones((size[0], size[1], 3), dtype=np.uint8) * 128
        
        # Добавление "кузова" автомобиля
        car_color = np.random.randint(50, 200, 3)
        cv2.rectangle(img, (30, 80), (190, 180), car_color.tolist(), -1)
        
        # Добавление "окон"
        window_color = [200, 220, 240]
        cv2.rectangle(img, (50, 90), (170, 130), window_color, -1)
        
        # Добавление "колес"
        wheel_color = [40, 40, 40]
        cv2.circle(img, (60, 170), 15, wheel_color, -1)
        cv2.circle(img, (160, 170), 15, wheel_color, -1)
        
        # Применение эффектов в зависимости от состояния
        if cleanliness == "dirty":
            # Добавление грязи
            dirt_overlay = np.random.randint(0, 100, (size[0], size[1], 3))
            dirt_mask = np.random.random((size[0], size[1])) < 0.3
            img[dirt_mask] = np.clip(img[dirt_mask] - dirt_overlay[dirt_mask], 0, 255)
            
            # Добавление пятен
            for _ in range(np.random.randint(5, 15)):
                center = (np.random.randint(0, size[1]), np.random.randint(0, size[0]))
                radius = np.random.randint(3, 10)
                color = np.random.randint(20, 80, 3).tolist()
                cv2.circle(img, center, radius, color, -1)
        
        if damage == "damaged":
            # Добавление царапин
            for _ in range(np.random.randint(3, 8)):
                pt1 = (np.random.randint(0, size[1]), np.random.randint(0, size[0]))
                pt2 = (np.random.randint(0, size[1]), np.random.randint(0, size[0]))
                cv2.line(img, pt1, pt2, [0, 0, 0], np.random.randint(1, 3))
            
            # Добавление вмятин (темные области)
            for _ in range(np.random.randint(1, 4)):
                center = (np.random.randint(30, size[1]-30), np.random.randint(80, 180))
                axes = (np.random.randint(10, 25), np.random.randint(5, 15))
                angle = np.random.randint(0, 180)
                cv2.ellipse(img, center, axes, angle, 0, 360, [20, 20, 20], -1)
        
        # Добавление шума для реалистичности
        noise = np.random.normal(0, 10, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return img
    
    def download_roboflow_dataset(self, dataset_url, dataset_name, api_key=None):
        """Загрузка конкретного датасета с Roboflow Universe"""
        print(f"📥 Загрузка датасета: {dataset_name}")
        
        try:
            # Извлечение информации из URL
            if "universe.roboflow.com" in dataset_url:
                parts = dataset_url.split("/")
                workspace = parts[-2]
                project = parts[-1]
                
                # Формирование URL для загрузки
                if api_key:
                    download_url = f"https://universe.roboflow.com/ds/{workspace}/{project}/1/download/yolov8"
                    headers = {"Authorization": f"Bearer {api_key}"}
                else:
                    # Попытка загрузки без API ключа (публичные датасеты)
                    download_url = f"https://universe.roboflow.com/{workspace}/{project}/dataset/1/download/yolov8"
                    headers = {}
                
                print(f"🔗 URL загрузки: {download_url}")
                
                # Создание директории для датасета
                dataset_dir = self.data_dir / "roboflow_datasets" / dataset_name
                dataset_dir.mkdir(parents=True, exist_ok=True)
                
                # Попытка загрузки
                response = requests.get(download_url, headers=headers, stream=True)
                
                if response.status_code == 200:
                    zip_path = dataset_dir / f"{dataset_name}.zip"
                    
                    # Загрузка файла
                    with open(zip_path, 'wb') as f:
                        for chunk in tqdm(response.iter_content(chunk_size=8192), 
                                        desc=f"Загрузка {dataset_name}"):
                            f.write(chunk)
                    
                    # Распаковка
                    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                        zip_ref.extractall(dataset_dir)
                    
                    # Удаление zip файла
                    zip_path.unlink()
                    
                    print(f"✅ Датасет {dataset_name} успешно загружен")
                    return dataset_dir
                    
                else:
                    print(f"❌ Ошибка загрузки {dataset_name}: {response.status_code}")
                    if response.status_code == 401:
                        print("🔑 Требуется API ключ Roboflow")
                    return None
                    
        except Exception as e:
            print(f"❌ Ошибка при загрузке {dataset_name}: {str(e)}")
            return None
    
    def download_real_datasets(self):
        """Загрузка реальных датасетов с Roboflow Universe"""
        print("🌐 Загрузка реальных датасетов с Roboflow Universe...")
        
        # Обновленная информация о датасетах
        roboflow_datasets = {
            "rust_scratch": {
                "url": "https://universe.roboflow.com/seva-at1qy/rust-and-scrach",
                "description": "Rust and Scratch Dataset",
                "classes": ["rust", "scratch", "clean"]
            },
            "car_damage": {
                "url": "https://universe.roboflow.com/carpro/car-scratch-and-dent", 
                "description": "Car Scratch and Dent Dataset",
                "classes": ["scratch", "dent", "clean"]
            },
            "car_scratch": {
                "url": "https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs",
                "description": "Car Scratch Dataset",
                "classes": ["scratch", "clean"]
            }
        }
        
        downloaded_datasets = []
        
        for dataset_name, info in roboflow_datasets.items():
            print(f"\n📦 Обработка датасета: {info['description']}")
            
            # Попытка загрузки датасета
            dataset_dir = self.download_roboflow_dataset(
                info["url"], 
                dataset_name, 
                self.api_key
            )
            
            if dataset_dir:
                downloaded_datasets.append({
                    "name": dataset_name,
                    "path": dataset_dir,
                    "info": info
                })
                
                # Сохранение информации о датасете
                dataset_info = {
                    "name": dataset_name,
                    "description": info["description"],
                    "url": info["url"],
                    "classes": info["classes"],
                    "status": "downloaded",
                    "download_date": pd.Timestamp.now().isoformat()
                }
                
                with open(dataset_dir / "dataset_info.json", "w", encoding="utf-8") as f:
                    json.dump(dataset_info, f, indent=2, ensure_ascii=False)
        
        if downloaded_datasets:
            print(f"\n✅ Успешно загружено {len(downloaded_datasets)} датасетов")
            self.process_roboflow_data(downloaded_datasets)
        else:
            print("\n⚠️  Не удалось загрузить датасеты")
            print("💡 Попробуйте:")
            print("   1. Получить API ключ на roboflow.com")
            print("   2. Установить переменную окружения ROBOFLOW_API_KEY")
            print("   3. Или передать api_key при инициализации")
        
        return downloaded_datasets
    
    def process_roboflow_data(self, downloaded_datasets):
        """Обработка и интеграция загруженных данных Roboflow"""
        print("\n🔄 Обработка загруженных данных Roboflow...")
        
        processed_images = []
        
        for dataset in downloaded_datasets:
            dataset_name = dataset["name"]
            dataset_path = dataset["path"]
            dataset_info = dataset["info"]
            
            print(f"\n📂 Обработка датасета: {dataset_name}")
            
            # Поиск изображений в датасете
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            
            for root, dirs, files in os.walk(dataset_path):
                for file in files:
                    if any(file.lower().endswith(ext) for ext in image_extensions):
                        img_path = Path(root) / file
                        
                        # Определение класса на основе пути или имени файла
                        class_info = self.classify_roboflow_image(
                            img_path, dataset_name, dataset_info["classes"]
                        )
                        
                        if class_info:
                            processed_images.append({
                                "original_path": str(img_path),
                                "dataset_source": dataset_name,
                                "cleanliness": class_info["cleanliness"],
                                "damage": class_info["damage"],
                                "confidence": class_info.get("confidence", 0.8)
                            })
        
        # Копирование изображений в структуру проекта
        if processed_images:
            self.integrate_roboflow_images(processed_images)
            print(f"\n✅ Обработано {len(processed_images)} изображений из Roboflow")
        else:
            print("\n⚠️  Не найдено подходящих изображений для обработки")
    
    def classify_roboflow_image(self, img_path, dataset_name, classes):
        """Классификация изображения из Roboflow датасета"""
        path_str = str(img_path).lower()
        filename = img_path.name.lower()
        
        # Определение повреждений
        damage = "intact"
        if any(keyword in path_str or keyword in filename 
               for keyword in ["scratch", "dent", "damage", "rust", "crack"]):
            damage = "damaged"
        
        # Определение чистоты (по умолчанию считаем грязными поврежденные)
        cleanliness = "clean"
        if damage == "damaged" or any(keyword in path_str or keyword in filename 
                                     for keyword in ["dirty", "mud", "dust", "rust"]):
            cleanliness = "dirty"
        
        # Специальная логика для разных датасетов
        if dataset_name == "rust_scratch":
            if "rust" in path_str or "rust" in filename:
                cleanliness = "dirty"
                damage = "damaged"
            elif "clean" in path_str or "clean" in filename:
                cleanliness = "clean"
                damage = "intact"
        
        elif dataset_name == "car_damage":
            if "scratch" in path_str or "dent" in path_str:
                damage = "damaged"
                cleanliness = "clean"  # Предполагаем чистые но поврежденные
        
        return {
            "cleanliness": cleanliness,
            "damage": damage,
            "confidence": 0.8
        }
    
    def integrate_roboflow_images(self, processed_images):
        """Интеграция обработанных изображений в структуру проекта"""
        print("\n🔗 Интеграция изображений в структуру проекта...")
        
        # Создание директории для Roboflow изображений
        roboflow_dir = self.data_dir / "roboflow_integrated"
        roboflow_dir.mkdir(exist_ok=True)
        
        # Распределение по train/val/test (80/15/5)
        np.random.shuffle(processed_images)
        total = len(processed_images)
        train_split = int(total * 0.8)
        val_split = int(total * 0.15)
        
        splits = {
            "train": processed_images[:train_split],
            "val": processed_images[train_split:train_split + val_split],
            "test": processed_images[train_split + val_split:]
        }
        
        integrated_annotations = []
        
        for split_name, images in splits.items():
            split_dir = roboflow_dir / split_name
            split_dir.mkdir(exist_ok=True)
            
            for i, img_info in enumerate(images):
                # Создание подпапок для классов
                class_folder = f"{img_info['cleanliness']}_{img_info['damage']}"
                class_dir = split_dir / class_folder
                class_dir.mkdir(exist_ok=True)
                
                # Копирование изображения
                original_path = Path(img_info["original_path"])
                new_filename = f"roboflow_{img_info['dataset_source']}_{split_name}_{i:05d}{original_path.suffix}"
                new_path = class_dir / new_filename
                
                try:
                    shutil.copy2(original_path, new_path)
                    
                    # Создание аннотации
                    annotation = {
                        "image_path": str(new_path.relative_to(self.data_dir)),
                        "filename": new_filename,
                        "cleanliness": img_info["cleanliness"],
                        "damage": img_info["damage"],
                        "cleanliness_label": 0 if img_info["cleanliness"] == "clean" else 1,
                        "damage_label": 0 if img_info["damage"] == "intact" else 1,
                        "split": split_name,
                        "source": "roboflow",
                        "dataset_source": img_info["dataset_source"],
                        "confidence": img_info["confidence"]
                    }
                    
                    # Получение размеров изображения
                    try:
                        img = cv2.imread(str(new_path))
                        if img is not None:
                            annotation["height"] = img.shape[0]
                            annotation["width"] = img.shape[1]
                        else:
                            annotation["height"] = 224
                            annotation["width"] = 224
                    except:
                        annotation["height"] = 224
                        annotation["width"] = 224
                    
                    integrated_annotations.append(annotation)
                    
                except Exception as e:
                    print(f"⚠️  Ошибка копирования {original_path}: {e}")
        
        # Сохранение аннотаций Roboflow данных
        if integrated_annotations:
            roboflow_annotations_df = pd.DataFrame(integrated_annotations)
            roboflow_annotations_path = self.data_dir / "annotations" / "roboflow_annotations.csv"
            roboflow_annotations_df.to_csv(roboflow_annotations_path, index=False)
            
            # Объединение с основными аннотациями если они существуют
            main_annotations_path = self.data_dir / "annotations" / "dataset_annotations.csv"
            if main_annotations_path.exists():
                main_df = pd.read_csv(main_annotations_path)
                combined_df = pd.concat([main_df, roboflow_annotations_df], ignore_index=True)
                combined_df.to_csv(main_annotations_path, index=False)
                print(f"✅ Объединено {len(roboflow_annotations_df)} Roboflow изображений с основным датасетом")
            else:
                roboflow_annotations_df.to_csv(main_annotations_path, index=False)
                print(f"✅ Создан новый датасет с {len(roboflow_annotations_df)} Roboflow изображениями")
    
    def create_data_config(self):
        """Создание конфигурационного файла для данных"""
        config = {
            "dataset": {
                "name": "car_condition_dataset",
                "version": "1.0",
                "description": "Dataset for car condition classification"
            },
            "classes": {
                "cleanliness": {
                    "0": "clean",
                    "1": "dirty"
                },
                "damage": {
                    "0": "intact", 
                    "1": "damaged"
                }
            },
            "paths": {
                "train": str(self.data_dir / "train"),
                "val": str(self.data_dir / "val"),
                "test": str(self.data_dir / "test"),
                "annotations": str(self.data_dir / "annotations")
            },
            "preprocessing": {
                "image_size": [224, 224],
                "normalization": {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225]
                },
                "augmentation": {
                    "horizontal_flip": True,
                    "rotation": 10,
                    "brightness": 0.2,
                    "contrast": 0.2
                }
            }
        }
        
        config_path = self.data_dir / "data_config.yaml"
        with open(config_path, "w", encoding="utf-8") as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        
        print(f"✅ Конфигурация данных сохранена: {config_path}")
        return config
    
    def validate_dataset(self):
        """Валидация созданного датасета"""
        print("🔍 Валидация датасета...")
        
        annotations_path = self.data_dir / "annotations" / "dataset_annotations.csv"
        if not annotations_path.exists():
            print("❌ Файл аннотаций не найден")
            return False
        
        df = pd.read_csv(annotations_path)
        
        # Проверка баланса классов
        print("\n📊 Статистика датасета:")
        print(f"Общее количество изображений: {len(df)}")
        
        print("\nРаспределение по чистоте:")
        cleanliness_counts = df['cleanliness'].value_counts()
        for cls, count in cleanliness_counts.items():
            print(f"  {cls}: {count} ({count/len(df)*100:.1f}%)")
        
        print("\nРаспределение по повреждениям:")
        damage_counts = df['damage'].value_counts()
        for cls, count in damage_counts.items():
            print(f"  {cls}: {count} ({count/len(df)*100:.1f}%)")
        
        print("\nРаспределение по разбиениям:")
        split_counts = df['split'].value_counts()
        for split, count in split_counts.items():
            print(f"  {split}: {count} ({count/len(df)*100:.1f}%)")
        
        # Проверка существования файлов
        missing_files = 0
        for _, row in df.iterrows():
            img_path = self.data_dir / row['image_path']
            if not img_path.exists():
                missing_files += 1
        
        if missing_files > 0:
            print(f"⚠️  Отсутствует {missing_files} файлов изображений")
        else:
            print("✅ Все файлы изображений найдены")
        
        return missing_files == 0
    
    def get_dataset_stats(self):
        """Получение статистики датасета"""
        annotations_path = self.data_dir / "annotations" / "dataset_annotations.csv"
        if not annotations_path.exists():
            return None
        
        df = pd.read_csv(annotations_path)
        
        stats = {
            "total_images": len(df),
            "splits": df['split'].value_counts().to_dict(),
            "cleanliness_distribution": df['cleanliness'].value_counts().to_dict(),
            "damage_distribution": df['damage'].value_counts().to_dict(),
            "combined_classes": df.groupby(['cleanliness', 'damage']).size().to_dict()
        }
        
        return stats

def main():
    """Основная функция для загрузки и подготовки данных"""
    print("🚗 Загрузка и подготовка датасетов для Jolyn Bolsyn")
    print("="*60)
    
    # Инициализация загрузчика
    downloader = RoboflowDatasetDownloader()
    
    # Создание синтетического датасета
    annotations_df = downloader.create_synthetic_dataset(num_samples=2000)
    
    # Попытка загрузки реальных данных
    real_data_dir = downloader.download_real_datasets()
    
    # Создание конфигурации
    config = downloader.create_data_config()
    
    # Валидация
    is_valid = downloader.validate_dataset()
    
    # Статистика
    stats = downloader.get_dataset_stats()
    
    print("\n" + "="*60)
    print("✅ ПОДГОТОВКА ДАННЫХ ЗАВЕРШЕНА")
    print("="*60)
    
    if is_valid:
        print("🎯 Датасет готов для обучения модели")
        print(f"📁 Данные сохранены в: {downloader.data_dir}")
        print(f"📊 Всего изображений: {stats['total_images']}")
        print("\n🚀 Следующий шаг: запустите обучение модели")
        print("   python ml_model/train_real_model.py")
    else:
        print("❌ Обнаружены проблемы с датасетом")
    
    return downloader, stats

if __name__ == "__main__":
    downloader, stats = main()