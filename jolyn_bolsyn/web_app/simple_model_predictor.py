#!/usr/bin/env python3
"""
Предиктор для простой обученной модели
"""

import os
import pickle
import json
from typing import Union, Dict, Any
# Import the real AI model
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml_model'))
try:
    from enhanced_car_model import EnhancedCarPredictor
    ENHANCED_MODEL_AVAILABLE = True
except ImportError:
    ENHANCED_MODEL_AVAILABLE = False
    print("⚠️ Enhanced AI model not available, falling back to simple model")

class SimpleModelPredictor:
    """Предиктор для простой обученной модели"""
    
    def __init__(self, model_path: str = None):
        self.model = None
        self.enhanced_model = None
        self.model_info = None
        self.model_loaded = False
        self.enhanced_model_loaded = False
        
        if model_path is None:
            # Поиск модели в стандартных местах
            possible_paths = [
                os.path.join(os.path.dirname(__file__), '..', 'models', 'simple_trained_model.pkl'),
                os.path.join('models', 'simple_trained_model.pkl'),
                'simple_trained_model.pkl'
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
        
        # Try to load the enhanced AI model first
        self._load_enhanced_model()
        
        # If enhanced model fails, try to load the simple model
        if not self.enhanced_model_loaded:
            if model_path and os.path.exists(model_path):
                self._load_model(model_path)
            else:
                print("⚠️ Простая обученная модель не найдена")
    
    def _load_enhanced_model(self):
        """Загрузка улучшенной AI модели"""
        if not ENHANCED_MODEL_AVAILABLE:
            return
            
        try:
            # Поиск файлов улучшенной модели
            possible_paths = [
                os.path.join(os.path.dirname(__file__), '..', 'models', 'best_car_condition_model.pth'),
                os.path.join(os.path.dirname(__file__), '..', 'models', 'enhanced_car_model.pth'),
                os.path.join('models', 'best_car_condition_model.pth'),
                'best_car_condition_model.pth'
            ]
            
            model_path = None
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            # Инициализация улучшенной модели
            self.enhanced_model = EnhancedCarPredictor(model_path)
            if self.enhanced_model.model:
                self.enhanced_model_loaded = True
                self.model_info = self.enhanced_model.model_info
                print(f"✅ Загружена улучшенная AI модель: {model_path or 'базовая модель'}")
            else:
                print("⚠️ Улучшенная AI модель не смогла инициализироваться")
                
        except Exception as e:
            print(f"❌ Ошибка загрузки улучшенной модели: {e}")
            self.enhanced_model = None
            self.enhanced_model_loaded = False
    
    def _load_model(self, model_path: str):
        """Загрузка модели из файла"""
        try:
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            self.model_loaded = True
            print(f"✅ Простая обученная модель загружена: {model_path}")
            
            # Загрузка метаданных если есть
            metadata_path = model_path.replace('.pkl', '_info.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r', encoding='utf-8') as f:
                    self.model_info = json.load(f)
                print(f"✅ Метаданные модели загружены: {metadata_path}")
            
        except Exception as e:
            print(f"❌ Ошибка загрузки простой модели: {e}")
            self.model_loaded = False
    
    def predict(self, image_input) -> Dict[str, Any]:
        """Выполнение предсказания"""
        # Попробовать использовать улучшенную модель сначала
        if self.enhanced_model_loaded and self.enhanced_model:
            try:
                result = self.enhanced_model.predict(image_input)
                
                # Convert enhanced model results to simple model format for compatibility
                converted_result = self._convert_enhanced_to_simple_format(result)
                converted_result['model_status'] = 'enhanced_ai_model_loaded'
                converted_result['model_type'] = 'enhanced_ai'
                converted_result['enhanced_analysis'] = True
                
                return converted_result
            except Exception as e:
                print(f"❌ Ошибка предсказания улучшенной модели: {e}")
        
        # Fallback к простой модели
        if not self.model_loaded or not self.model:
            # Fallback к базовому предсказанию
            return self._fallback_prediction()
        
        try:
            # Получение предсказания от модели
            result = self.model.predict(image_input)
            
            # Добавление дополнительной информации
            result['model_status'] = 'trained_model_loaded'
            result['model_type'] = 'simple_trained'
            
            if self.model_info:
                result['training_accuracy'] = self.model_info.get('training_info', {}).get('accuracy', {})
            
            return result
            
        except Exception as e:
            print(f"❌ Ошибка предсказания: {e}")
            return self._fallback_prediction()
    
    def _convert_enhanced_to_simple_format(self, enhanced_result):
        """Конвертация результатов улучшенной модели в формат простой модели"""
        predictions = enhanced_result.get('predictions', {})
        
        # Извлечение данных о чистоте
        cleanliness_data = predictions.get('cleanliness', {})
        cleanliness_index = cleanliness_data.get('prediction_index', 0)
        cleanliness_confidence = cleanliness_data.get('confidence', 0.5)
        
        # Конвертация индекса чистоты в простой формат (0-3 -> clean/dirty)
        is_clean = cleanliness_index <= 1  # очень чистый или чистый
        cleanliness_prob = 1.0 - (cleanliness_index / 3.0)  # нормализация
        
        # Извлечение данных о повреждениях
        damage_data = predictions.get('damage', {})
        damage_index = damage_data.get('prediction_index', 0)
        damage_confidence = damage_data.get('confidence', 0.5)
        
        # Конвертация индекса повреждений в простой формат (0-4 -> intact/damaged)
        is_intact = damage_index <= 1  # отличное или хорошее состояние
        damage_prob = damage_index / 4.0  # нормализация
        
        return {
            'cleanliness': {
                'prediction': 'Чистый' if is_clean else 'Грязный',
                'confidence': cleanliness_confidence,
                'probabilities': {
                    'Чистый': cleanliness_prob,
                    'Грязный': 1 - cleanliness_prob
                },
                'detailed': cleanliness_data.get('prediction', 'unknown')
            },
            'damage': {
                'prediction': 'Целый' if is_intact else 'Битый',
                'confidence': damage_confidence,
                'probabilities': {
                    'Целый': 1 - damage_prob,
                    'Битый': damage_prob
                },
                'detailed': damage_data.get('prediction', 'unknown')
            },
            'overall_condition': enhanced_result.get('overall_condition', 'Unknown'),
            'enhanced_predictions': predictions,  # Сохранение полных результатов
            'model_info': enhanced_result.get('model_info', {})
        }
    
    def _fallback_prediction(self) -> Dict[str, Any]:
        """Резервное предсказание при ошибке"""
        print("⚠️ ВНИМАНИЕ: Используется fallback предсказание вместо AI модели!")
        import random
        
        scenarios = [
            {'clean': 0.85, 'intact': 0.90},
            {'clean': 0.25, 'intact': 0.88},
            {'clean': 0.80, 'intact': 0.30},
            {'clean': 0.20, 'intact': 0.25}
        ]
        
        scenario = random.choice(scenarios)
        
        return {
            'cleanliness': {
                'prediction': 'Чистый' if scenario['clean'] > 0.5 else 'Грязный',
                'confidence': scenario['clean'] if scenario['clean'] > 0.5 else 1 - scenario['clean'],
                'probabilities': {
                    'Чистый': scenario['clean'],
                    'Грязный': 1 - scenario['clean']
                }
            },
            'damage': {
                'prediction': 'Целый' if scenario['intact'] > 0.5 else 'Битый',
                'confidence': scenario['intact'] if scenario['intact'] > 0.5 else 1 - scenario['intact'],
                'probabilities': {
                    'Целый': scenario['intact'],
                    'Битый': 1 - scenario['intact']
                }
            },
            'model_info': {
                'type': 'fallback_prediction',
                'accuracy': 0.75,
                'note': 'Using fallback predictions - AI model not available!'
            },
            'model_status': 'fallback_mode',
            'model_type': 'fallback'
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Получение информации о модели"""
        if self.model_loaded and self.model_info:
            return {
                'loaded': True,
                'type': 'simple_trained',
                'accuracy': self.model_info.get('training_info', {}).get('accuracy', {}),
                'dataset_size': self.model_info.get('training_info', {}).get('dataset_size', 'unknown'),
                'created_at': self.model_info.get('training_info', {}).get('created_at', 'unknown')
            }
        elif self.model_loaded:
            return {
                'loaded': True,
                'type': 'simple_trained',
                'info': 'Модель загружена, метаданные недоступны'
            }
        else:
            return {
                'loaded': False,
                'type': 'not_loaded',
                'info': 'Модель не загружена'
            }
    
    def is_available(self) -> bool:
        """Проверка доступности модели"""
        return (self.enhanced_model_loaded and self.enhanced_model is not None) or (self.model_loaded and self.model is not None)
    
    def get_overall_condition(self, prediction_result: Dict[str, Any]) -> str:
        """Получение общего состояния автомобиля на основе результатов предсказания"""
        try:
            # Извлекаем вероятности из результата предсказания
            clean_prob = prediction_result.get('cleanliness', {}).get('probabilities', {}).get('Чистый', 0.5)
            intact_prob = prediction_result.get('damage', {}).get('probabilities', {}).get('Целый', 0.5)
            
            # Вычисляем общую оценку состояния
            overall_score = (clean_prob + intact_prob) / 2
            
            # Определяем категорию состояния
            if overall_score >= 0.8:
                return "Отличное состояние"
            elif overall_score >= 0.6:
                return "Хорошее состояние"
            elif overall_score >= 0.4:
                return "Удовлетворительное состояние"
            else:
                return "Плохое состояние"
                
        except Exception as e:
            print(f"❌ Ошибка определения общего состояния: {e}")
            return "Состояние не определено"

# Функция для тестирования
def test_predictor():
    """Тестирование предиктора"""
    print("🧪 Тестирование SimpleModelPredictor...")
    
    predictor = SimpleModelPredictor()
    
    if predictor.is_available():
        print("✅ Предиктор готов к работе")
        
        # Тест предсказания
        result = predictor.predict(b"test_image_data")
        print(f"Результат: {result['cleanliness']['prediction']} / {result['damage']['prediction']}")
        
        # Информация о модели
        info = predictor.get_model_info()
        print(f"Информация о модели: {info}")
    else:
        print("⚠️ Предиктор работает в режиме fallback")
        result = predictor.predict(b"test_image_data")
        print(f"Fallback результат: {result['cleanliness']['prediction']} / {result['damage']['prediction']}")

if __name__ == "__main__":
    test_predictor()