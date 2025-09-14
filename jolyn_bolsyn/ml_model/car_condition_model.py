import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image
import os

class CarConditionClassifier(nn.Module):
    """Модель для классификации состояния автомобиля по двум параметрам:
    1. Чистота (чистый/грязный)
    2. Целостность (битый/небитый)
    """
    
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2):
        super(CarConditionClassifier, self).__init__()
        
        # Используем предобученную ResNet50 как backbone
        self.backbone = models.resnet50(pretrained=True)
        
        # Заморозим первые слои для transfer learning
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
            
        # Получаем размер признаков из последнего слоя ResNet
        num_features = self.backbone.fc.in_features
        
        # Убираем последний полносвязный слой ResNet
        self.backbone.fc = nn.Identity()
        
        # Добавляем общий слой признаков
        self.feature_layer = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Отдельные головы для каждой задачи классификации
        self.cleanliness_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes_cleanliness)
        )
        
        self.damage_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, num_classes_damage)
        )
    
    def forward(self, x):
        # Извлечение признаков через backbone
        features = self.backbone(x)
        
        # Общий слой признаков
        shared_features = self.feature_layer(features)
        
        # Предсказания для каждой задачи
        cleanliness_output = self.cleanliness_head(shared_features)
        damage_output = self.damage_head(shared_features)
        
        return cleanliness_output, damage_output

class CarConditionPredictor:
    """Класс для загрузки модели и выполнения предсказаний"""
    
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_loaded = False
        self.model_info = {}
        
        # Трансформации для предобработки изображений
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Метки классов
        self.cleanliness_labels = ['Чистый', 'Грязный']
        self.damage_labels = ['Целый', 'Битый']
        
        # Инициализация модели
        self._initialize_model(model_path)
        
        if self.model:
            self.model.to(self.device)
            self.model.eval()
    
    def _initialize_model(self, model_path=None):
        """Инициализация модели с возможностью загрузки весов"""
        try:
            if model_path and os.path.exists(model_path):
                # Загрузка обученной модели
                checkpoint = torch.load(model_path, map_location=self.device)
                
                # Проверяем, есть ли информация о конфигурации модели
                if 'config' in checkpoint:
                    config = checkpoint['config']
                    print(f"Загружена конфигурация модели: {config.get('dataset', {}).get('name', 'unknown')}")
                
                # Создаем модель с правильной архитектурой
                if 'model_state_dict' in checkpoint:
                    # Это новая обученная модель
                    self.model = self._create_improved_model()
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    self.model_loaded = True
                    self.model_info = {
                        'type': 'trained_model',
                        'epoch': checkpoint.get('epoch', 'unknown'),
                        'accuracy': checkpoint.get('best_val_loss', 'unknown')
                    }
                    print(f"✅ Загружена обученная модель (эпоха: {checkpoint.get('epoch', '?')})")
                else:
                    # Старый формат модели
                    self.model = CarConditionClassifier()
                    self.model.load_state_dict(checkpoint)
                    self.model_loaded = True
                    self.model_info = {'type': 'legacy_model'}
                    print("✅ Загружена модель (старый формат)")
            else:
                # Создаем базовую модель без весов
                self.model = CarConditionClassifier()
                self.model_loaded = False
                self.model_info = {'type': 'base_model'}
                print("⚠️ Создана базовая модель без обученных весов")
                
        except Exception as e:
            print(f"❌ Ошибка инициализации модели: {e}")
            # Fallback к базовой модели
            self.model = CarConditionClassifier()
            self.model_loaded = False
            self.model_info = {'type': 'fallback_model', 'error': str(e)}
    
    def _create_improved_model(self):
        """Создание улучшенной модели (совместимой с train_real_model.py)"""
        try:
            # Попытка импорта улучшенной модели
            import sys
            sys.path.append(os.path.dirname(__file__))
            from train_real_model import ImprovedCarConditionModel
            return ImprovedCarConditionModel()
        except ImportError:
            # Fallback к базовой модели
            print("⚠️ Улучшенная модель недоступна, используется базовая")
            return CarConditionClassifier()
    
    def load_model(self, model_path):
        """Загрузка весов модели (устаревший метод, используется _initialize_model)"""
        print(f"⚠️ Используется устаревший метод load_model. Рекомендуется передать путь в конструктор.")
        self._initialize_model(model_path)
    
    def preprocess_image(self, image_path_or_array):
        """Предобработка изображения для модели"""
        if isinstance(image_path_or_array, str):
            # Загрузка из файла
            image = Image.open(image_path_or_array).convert('RGB')
        elif isinstance(image_path_or_array, np.ndarray):
            # Конвертация из numpy array
            image = Image.fromarray(cv2.cvtColor(image_path_or_array, cv2.COLOR_BGR2RGB))
        else:
            # Уже PIL Image
            image = image_path_or_array.convert('RGB')
        
        # Применение трансформаций
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def predict(self, image_input):
        """Выполнение предсказания состояния автомобиля"""
        if not self.model:
            raise RuntimeError("Модель не инициализирована")
            
        with torch.no_grad():
            # Предобработка изображения
            image_tensor = self.preprocess_image(image_input)
            
            # Получение предсказаний
            cleanliness_output, damage_output = self.model(image_tensor)
            
            # Применение softmax для получения вероятностей
            cleanliness_probs = F.softmax(cleanliness_output, dim=1)
            damage_probs = F.softmax(damage_output, dim=1)
            
            # Получение предсказанных классов
            cleanliness_pred = torch.argmax(cleanliness_probs, dim=1).item()
            damage_pred = torch.argmax(damage_probs, dim=1).item()
            
            # Корректировка уверенности для необученной модели
            confidence_multiplier = 1.0 if self.model_loaded else 0.6
            
            # Формирование результата
            result = {
                'cleanliness': {
                    'prediction': self.cleanliness_labels[cleanliness_pred],
                    'confidence': cleanliness_probs[0][cleanliness_pred].item() * confidence_multiplier,
                    'probabilities': {
                        self.cleanliness_labels[i]: cleanliness_probs[0][i].item() * confidence_multiplier
                        for i in range(len(self.cleanliness_labels))
                    }
                },
                'damage': {
                    'prediction': self.damage_labels[damage_pred],
                    'confidence': damage_probs[0][damage_pred].item() * confidence_multiplier,
                    'probabilities': {
                        self.damage_labels[i]: damage_probs[0][i].item() * confidence_multiplier
                        for i in range(len(self.damage_labels))
                    }
                },
                'model_info': self.model_info
            }
            
            return result
    
    def get_overall_condition(self, prediction_result):
        """Получение общей оценки состояния автомобиля"""
        cleanliness = prediction_result['cleanliness']['prediction']
        damage = prediction_result['damage']['prediction']
        
        if cleanliness == 'Чистый' and damage == 'Целый':
            return 'Отличное состояние'
        elif cleanliness == 'Чистый' and damage == 'Битый':
            return 'Требует ремонта'
        elif cleanliness == 'Грязный' and damage == 'Целый':
            return 'Требует мойки'
        else:
            return 'Плохое состояние'

# Функция для создания демо-модели (заглушка для тестирования)
def create_demo_model():
    """Создание демо-модели для тестирования без обучения"""
    model = CarConditionClassifier()
    # Инициализация весов случайными значениями
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    return model

    def get_model_info(self):
        """Получение информации о модели"""
        return {
            'loaded': self.model_loaded,
            'device': str(self.device),
            'info': self.model_info,
            'architecture': type(self.model).__name__ if self.model else None
        }

if __name__ == "__main__":
    # Тестирование модели
    print("🧪 Тестирование модели...")
    
    # Тест без модели
    predictor = CarConditionPredictor()
    print(f"Базовая модель: {predictor.get_model_info()}")
    
    # Тест с поиском обученной модели
    model_paths = [
        '../models/best_car_condition_model.pth',
        '../models/best_model.pth'
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            print(f"\n🔍 Найдена модель: {model_path}")
            predictor_trained = CarConditionPredictor(model_path)
            print(f"Обученная модель: {predictor_trained.get_model_info()}")
            break
    else:
        print("\n⚠️ Обученные модели не найдены")
    
    print("\n✅ Тестирование завершено")