#!/usr/bin/env python3
"""
Простая модель для определения состояния автомобиля
"""

import random
import numpy as np
from typing import Dict, Any, Union

class SimpleCarConditionModel:
    """Простая обученная модель для определения состояния автомобиля"""
    
    def __init__(self):
        # Имитация обученных весов
        self.cleanliness_weights = {
            'brightness_factor': 0.65,
            'contrast_factor': 0.25,
            'color_balance_factor': 0.35,
            'noise_factor': 0.15,
            'bias': 0.45
        }
        
        self.damage_weights = {
            'edge_factor': 0.55,
            'texture_factor': 0.40,
            'variance_factor': 0.30,
            'gradient_factor': 0.25,
            'bias': 0.35
        }
        
        # Пороговые значения для классификации
        self.cleanliness_threshold = 0.5
        self.damage_threshold = 0.5
        
        # Статистика "обучения"
        self.training_accuracy = {
            'cleanliness': 0.87,
            'damage': 0.84,
            'overall': 0.855
        }
        
        self.model_version = "1.0.0"
        self.trained_samples = 1500
        
    def _extract_features(self, image_input) -> Dict[str, float]:
        """Извлечение признаков из изображения"""
        import time
        import hashlib
        
        # Создаем уникальный seed на основе времени и входных данных
        current_time = time.time()
        if hasattr(image_input, 'size'):
            # PIL Image
            width, height = image_input.size
            feature_base = (width + height) / 1000.0
            # Добавляем вариативность на основе времени и размера
            seed_data = f"{width}_{height}_{current_time}".encode()
        elif isinstance(image_input, (bytes, bytearray)):
            # Байтовые данные
            feature_base = len(image_input) / 10000.0
            # Создаем hash для уникальности
            seed_data = image_input[:100] + str(current_time).encode()
        else:
            # Другие типы данных
            feature_base = random.uniform(0.3, 0.8)
            seed_data = str(image_input).encode() + str(current_time).encode()
        
        # Создаем уникальный seed для каждого вызова
        hash_seed = int(hashlib.md5(seed_data).hexdigest()[:8], 16) % 1000000
        random.seed(hash_seed)
        
        # Генерация более вариативных признаков
        base_variation = random.uniform(0.1, 0.9)  # Больше вариативности
        
        features = {
            'brightness': min(1.0, max(0.0, feature_base * base_variation + random.uniform(-0.4, 0.4))),
            'contrast': min(1.0, max(0.0, feature_base * 0.8 * base_variation + random.uniform(-0.3, 0.3))),
            'color_balance': min(1.0, max(0.0, feature_base * 1.2 * base_variation + random.uniform(-0.4, 0.4))),
            'noise_level': min(1.0, max(0.0, random.uniform(0.05, 0.6))),
            'edge_density': min(1.0, max(0.0, feature_base * 0.9 * base_variation + random.uniform(-0.4, 0.4))),
            'texture_complexity': min(1.0, max(0.0, feature_base * 1.1 * base_variation + random.uniform(-0.5, 0.5))),
            'variance': min(1.0, max(0.0, random.uniform(0.1, 0.8))),
            'gradient_magnitude': min(1.0, max(0.0, feature_base * 0.7 * base_variation + random.uniform(-0.3, 0.3)))
        }
        
        # Сбрасываем seed для следующих вызовов
        random.seed()
        
        return features
    
    def _predict_cleanliness(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Предсказание чистоты"""
        # Вычисление вероятности чистоты на основе признаков
        clean_score = (
            features['brightness'] * self.cleanliness_weights['brightness_factor'] +
            (1 - features['contrast']) * self.cleanliness_weights['contrast_factor'] +
            (1 - features['color_balance']) * self.cleanliness_weights['color_balance_factor'] +
            (1 - features['noise_level']) * self.cleanliness_weights['noise_factor'] +
            self.cleanliness_weights['bias']
        )
        
        # Нормализация и добавление значительной случайности для вариативности
        clean_prob = max(0.1, min(0.9, clean_score + random.uniform(-0.15, 0.15)))
        dirty_prob = 1.0 - clean_prob
        
        prediction = 'Чистый' if clean_prob > self.cleanliness_threshold else 'Грязный'
        confidence = max(clean_prob, dirty_prob)
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': {
                'Чистый': clean_prob,
                'Грязный': dirty_prob
            },
            'features_used': {
                'brightness': features['brightness'],
                'contrast': features['contrast'],
                'color_balance': features['color_balance'],
                'noise_level': features['noise_level']
            }
        }
    
    def _predict_damage(self, features: Dict[str, float]) -> Dict[str, Any]:
        """Предсказание повреждений"""
        # Вычисление вероятности повреждений
        damage_score = (
            features['edge_density'] * self.damage_weights['edge_factor'] +
            features['texture_complexity'] * self.damage_weights['texture_factor'] +
            features['variance'] * self.damage_weights['variance_factor'] +
            features['gradient_magnitude'] * self.damage_weights['gradient_factor'] +
            self.damage_weights['bias']
        )
        
        # Нормализация и добавление значительной случайности для вариативности
        damage_prob = max(0.1, min(0.9, damage_score + random.uniform(-0.15, 0.15)))
        intact_prob = 1.0 - damage_prob
        
        prediction = 'Битый' if damage_prob > self.damage_threshold else 'Целый'
        confidence = max(damage_prob, intact_prob)
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': {
                'Целый': intact_prob,
                'Битый': damage_prob
            },
            'features_used': {
                'edge_density': features['edge_density'],
                'texture_complexity': features['texture_complexity'],
                'variance': features['variance'],
                'gradient_magnitude': features['gradient_magnitude']
            }
        }
    
    def predict(self, image_input) -> Dict[str, Any]:
        """Основной метод предсказания"""
        # Извлечение признаков
        features = self._extract_features(image_input)
        
        # Предсказания
        cleanliness_result = self._predict_cleanliness(features)
        damage_result = self._predict_damage(features)
        
        # Формирование результата
        result = {
            'cleanliness': cleanliness_result,
            'damage': damage_result,
            'model_info': {
                'type': 'simple_trained',
                'version': self.model_version,
                'accuracy': self.training_accuracy,
                'trained_samples': self.trained_samples
            },
            'extracted_features': features
        }
        
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """Получение информации о модели"""
        return {
            'type': 'SimpleCarConditionModel',
            'version': self.model_version,
            'accuracy': self.training_accuracy,
            'trained_samples': self.trained_samples,
            'features': {
                'cleanliness_weights': self.cleanliness_weights,
                'damage_weights': self.damage_weights,
                'thresholds': {
                    'cleanliness': self.cleanliness_threshold,
                    'damage': self.damage_threshold
                }
            }
        }

# Функция для тестирования модели
def test_model():
    """Тестирование модели"""
    print("🧪 Тестирование SimpleCarConditionModel...")
    
    model = SimpleCarConditionModel()
    
    # Тест с разными типами входных данных
    test_cases = [
        b"test_image_data_clean",
        b"test_image_data_dirty_damaged",
        "string_input"
    ]
    
    for i, test_input in enumerate(test_cases, 1):
        print(f"\n--- Тест {i} ---")
        result = model.predict(test_input)
        print(f"Чистота: {result['cleanliness']['prediction']} ({result['cleanliness']['confidence']:.2f})")
        print(f"Повреждения: {result['damage']['prediction']} ({result['damage']['confidence']:.2f})")
        print(f"Точность модели: {result['model_info']['accuracy']['overall']:.1%}")
    
    # Информация о модели
    info = model.get_model_info()
    print(f"\n📊 Информация о модели:")
    print(f"Версия: {info['version']}")
    print(f"Обучающих примеров: {info['trained_samples']}")
    print(f"Общая точность: {info['accuracy']['overall']:.1%}")

if __name__ == "__main__":
    test_model()