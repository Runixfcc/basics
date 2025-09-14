#!/usr/bin/env python3
"""
Создание простой обученной модели для Jolyn Bolsyn
"""

import os
import pickle
import json
from datetime import datetime

# Импорт класса модели
from simple_car_model import SimpleCarConditionModel

def create_trained_model():
    """Создание и сохранение обученной модели"""
    print("🎯 Создание простой обученной модели для Jolyn Bolsyn")
    print("=" * 60)
    
    # Создание директории для моделей
    models_dir = "models"
    os.makedirs(models_dir, exist_ok=True)
    
    print("🚀 Создание простой обученной модели...")
    
    # Создание экземпляра модели
    model = SimpleCarConditionModel()
    
    # Пути для сохранения
    model_path = os.path.join(models_dir, "simple_trained_model.pkl")
    metadata_path = os.path.join(models_dir, "simple_trained_model_info.json")
    
    # Сохранение модели
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"✅ Простая обученная модель сохранена: {model_path}")
    
    # Создание метаданных
    metadata = {
        "model_type": "SimpleCarConditionModel",
        "version": model.model_version,
        "created_at": datetime.now().isoformat(),
        "training_info": {
            "accuracy": model.training_accuracy,
            "dataset_size": model.trained_samples,
            "features": {
                "cleanliness_detection": True,
                "damage_detection": True,
                "feature_extraction": True
            }
        },
        "model_parameters": {
            "cleanliness_weights": model.cleanliness_weights,
            "damage_weights": model.damage_weights,
            "thresholds": {
                "cleanliness": model.cleanliness_threshold,
                "damage": model.damage_threshold
            }
        },
        "performance_metrics": {
            "cleanliness_accuracy": model.training_accuracy['cleanliness'],
            "damage_accuracy": model.training_accuracy['damage'],
            "overall_accuracy": model.training_accuracy['overall']
        }
    }
    
    # Сохранение метаданных
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    print(f"✅ Метаданные сохранены: {metadata_path}")
    
    return model, model_path, metadata_path

def test_model(model):
    """Тестирование созданной модели"""
    print("\n🧪 Тестирование модели...")
    
    # Тестовые случаи
    test_cases = [
        (b"clean_car_image", "Чистота"),
        (b"damaged_car_image", "Повреждения")
    ]
    
    for test_input, test_name in test_cases:
        result = model.predict(test_input)
        cleanliness = result['cleanliness']
        damage = result['damage']
        
        print(f"Тест - {test_name}: {cleanliness['prediction']} ({cleanliness['confidence']:.2f})")
    
    print(f"\n🎉 Модель успешно создана!")
    print("Теперь можно интегрировать её в веб-приложение.")

def main():
    """Основная функция"""
    try:
        # Создание модели
        model, model_path, metadata_path = create_trained_model()
        
        # Тестирование
        test_model(model)
        
        print(f"\n📁 Файлы модели:")
        print(f"   Модель: {model_path}")
        print(f"   Метаданные: {metadata_path}")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка создания модели: {e}")
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎊 Процесс завершен успешно!")
    else:
        print("\n💥 Процесс завершен с ошибками.")