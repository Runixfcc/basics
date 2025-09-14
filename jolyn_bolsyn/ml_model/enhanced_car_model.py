#!/usr/bin/env python3
"""
Расширенная модель для многоклассовой классификации состояния автомобилей
Модель классифицирует автомобили по множественным параметрам
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import cv2
import numpy as np
from PIL import Image
import os
import json
from datetime import datetime

# Import Roboflow damage detector
try:
    from .roboflow_damage_detector import create_roboflow_detector
    ROBOFLOW_AVAILABLE = True
except ImportError:
    try:
        from roboflow_damage_detector import create_roboflow_detector
        ROBOFLOW_AVAILABLE = True
    except ImportError:
        ROBOFLOW_AVAILABLE = False

class EnhancedCarConditionModel(nn.Module):
    """Расширенная модель для многоклассовой классификации состояния автомобилей
    
    Классифицирует по следующим параметрам:
    1. Чистота (4 класса): очень чистый, чистый, грязный, очень грязный
    2. Повреждения кузова (5 классов): отличное, хорошее, царапины, вмятины, серьезные повреждения
    3. Состояние краски (4 класса): новая, хорошая, выцветшая, поврежденная
    4. Состояние кузова (5 классов): отличное, хорошее, удовлетворительное, плохое, критическое
    5. Возрастная категория (4 класса): новый, современный, старый, винтажный
    """
    
    def __init__(self, backbone='resnet50'):
        super(EnhancedCarConditionModel, self).__init__()
        
        # Количество классов для каждой задачи
        self.num_classes = {
            'cleanliness': 4,      # очень чистый, чистый, грязный, очень грязный
            'damage': 5,           # отличное, хорошее, царапины, вмятины, серьезные повреждения
            'paint_condition': 4,  # новая, хорошая, выцветшая, поврежденная
            'body_condition': 5,   # отличное, хорошее, удовлетворительное, плохое, критическое
            'age_category': 4      # новый, современный, старый, винтажный
        }
        
        # Метки классов
        self.class_labels = {
            'cleanliness': ['очень чистый', 'чистый', 'грязный', 'очень грязный'],
            'damage': ['отличное', 'хорошее', 'царапины', 'вмятины', 'серьезные повреждения'],
            'paint_condition': ['новая краска', 'хорошая краска', 'выцветшая краска', 'поврежденная краска'],
            'body_condition': ['отличное состояние кузова', 'хорошее состояние кузова', 'удовлетворительное состояние кузова', 'плохое состояние кузова', 'критическое состояние кузова'],
            'age_category': ['новый автомобиль', 'современный', 'старый', 'винтажный']
        }
        
        # Backbone модель
        if backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=True)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif backbone == 'efficientnet':
            self.backbone = models.efficientnet_b0(pretrained=True)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Неподдерживаемый backbone: {backbone}")
        
        # Заморозка ранних слоев
        self._freeze_early_layers()
        
        # Общий экстрактор признаков с attention
        self.shared_features = nn.Sequential(
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Multi-head attention для разных аспектов
        self.attention_heads = nn.ModuleDict({
            task: nn.Sequential(
                nn.Linear(512, 256),
                nn.Tanh(),
                nn.Linear(256, 1),
                nn.Sigmoid()
            ) for task in self.num_classes.keys()
        })
        
        # Специализированные головы для каждой задачи
        self.task_heads = nn.ModuleDict({
            task: nn.Sequential(
                nn.Linear(512, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(128, num_classes)
            ) for task, num_classes in self.num_classes.items()
        })
        
        # Дополнительный слой для комбинированного анализа
        self.fusion_layer = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128)
        )
    
    def _freeze_early_layers(self):
        """Заморозка ранних слоев для transfer learning"""
        total_params = list(self.backbone.parameters())
        freeze_until = int(len(total_params) * 0.6)
        
        for i, param in enumerate(total_params):
            if i < freeze_until:
                param.requires_grad = False
    
    def forward(self, x):
        # Извлечение базовых признаков
        backbone_features = self.backbone(x)
        
        # Общие признаки
        shared_features = self.shared_features(backbone_features)
        
        # Применение attention для каждой задачи
        task_outputs = {}
        attended_features = {}
        
        for task in self.num_classes.keys():
            # Attention для конкретной задачи
            attention_weight = self.attention_heads[task](shared_features)
            attended_feature = shared_features * attention_weight
            attended_features[task] = attended_feature
            
            # Предсказание для задачи
            task_outputs[task] = self.task_heads[task](attended_feature)
        
        return task_outputs

class EnhancedCarPredictor:
    """Предиктор для расширенной модели классификации автомобилей"""
    
    def __init__(self, model_path=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_loaded = False
        self.model_info = {}
        
        # Initialize Roboflow damage detector
        self.roboflow_detector = None
        if ROBOFLOW_AVAILABLE:
            try:
                self.roboflow_detector = create_roboflow_detector()
                print("✅ Roboflow damage detector integrated successfully")
            except Exception as e:
                print(f"⚠️ Roboflow integration failed: {e}")
        
        # Инициализация модели
        self._initialize_model(model_path)
        
        if self.model:
            self.model.to(self.device)
            self.model.eval()
        
        # Трансформации для предобработки
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _initialize_model(self, model_path=None):
        """Инициализация расширенной модели"""
        try:
            self.model = EnhancedCarConditionModel()
            
            if model_path and os.path.exists(model_path):
                # Попытка загрузки весов (если файл содержит веса PyTorch)
                try:
                    if model_path.endswith('.pth') and self._is_pytorch_model(model_path):
                        checkpoint = torch.load(model_path, map_location=self.device)
                        if 'model_state_dict' in checkpoint:
                            self.model.load_state_dict(checkpoint['model_state_dict'])
                            self.model_loaded = True
                            self.model_info = {'type': 'trained_enhanced_model'}
                            print(f"✅ Загружена обученная расширенная модель: {model_path}")
                        else:
                            print(f"⚠️ Файл модели не содержит весов PyTorch: {model_path}")
                    else:
                        print(f"⚠️ Файл не является моделью PyTorch: {model_path}")
                except Exception as e:
                    print(f"⚠️ Ошибка загрузки весов: {e}")
            
            if not self.model_loaded:
                self.model_info = {'type': 'base_enhanced_model'}
                print("⚠️ Используется базовая расширенная модель без обученных весов")
                
        except Exception as e:
            print(f"❌ Ошибка инициализации расширенной модели: {e}")
            self.model = None
            self.model_info = {'type': 'error', 'error': str(e)}
    
    def _is_pytorch_model(self, file_path):
        """Проверка, является ли файл моделью PyTorch"""
        try:
            torch.load(file_path, map_location='cpu')
            return True
        except:
            return False
    
    def preprocess_image(self, image_input):
        """Предобработка изображения"""
        if isinstance(image_input, str):
            image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        else:
            image = image_input.convert('RGB')
        
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def predict(self, image_input):
        """Выполнение многоклассового предсказания с интеграцией Roboflow"""
        if not self.model:
            raise RuntimeError("Модель не инициализирована")
        
        # Get PIL Image for Roboflow processing
        if isinstance(image_input, str):
            pil_image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, np.ndarray):
            pil_image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        else:
            pil_image = image_input.convert('RGB')
        
        # Roboflow damage detection
        roboflow_results = None
        if self.roboflow_detector and self.roboflow_detector.is_available():
            try:
                roboflow_results = self.roboflow_detector.detect_damages(pil_image)
            except Exception as e:
                print(f"Roboflow detection error: {e}")
                roboflow_results = None
        
        with torch.no_grad():
            # Предобработка изображения
            image_tensor = self.preprocess_image(image_input)
            
            # Получение предсказаний для всех задач
            task_outputs = self.model(image_tensor)
            
            # Обработка результатов
            predictions = {}
            confidence_multiplier = 1.0 if self.model_loaded else 0.7
            
            for task, output in task_outputs.items():
                # Применение softmax
                probs = F.softmax(output, dim=1)
                predicted_class = torch.argmax(probs, dim=1).item()
                confidence = probs[0][predicted_class].item() * confidence_multiplier
                
                # Enhance damage prediction with Roboflow results
                if task == 'damage' and roboflow_results and roboflow_results.get('available'):
                    enhanced_damage_prediction = self._enhance_damage_prediction(
                        predicted_class, confidence, roboflow_results
                    )
                    predicted_class = enhanced_damage_prediction['class']
                    confidence = enhanced_damage_prediction['confidence']
                
                # Формирование результата для задачи
                predictions[task] = {
                    'prediction': self.model.class_labels[task][predicted_class],
                    'prediction_index': predicted_class,
                    'confidence': confidence,
                    'probabilities': {
                        self.model.class_labels[task][i]: probs[0][i].item() * confidence_multiplier
                        for i in range(len(self.model.class_labels[task]))
                    }
                }
                
                # Add Roboflow-specific data for damage task
                if task == 'damage' and roboflow_results:
                    predictions[task]['roboflow_data'] = {
                        'damage_count': roboflow_results.get('damage_count', 0),
                        'damage_types': roboflow_results.get('damage_types', []),
                        'damage_severity': roboflow_results.get('damage_severity', 'unknown'),
                        'average_confidence': roboflow_results.get('average_confidence', 0),
                        'roboflow_available': roboflow_results.get('available', False)
                    }
            
            # Общая оценка состояния
            overall_condition = self._calculate_overall_condition(predictions)
            
            # Enhanced recommendations with Roboflow data
            enhanced_recommendations = []
            if roboflow_results and self.roboflow_detector:
                enhanced_recommendations = self.roboflow_detector.get_damage_recommendations(roboflow_results)
            
            return {
                'predictions': predictions,
                'overall_condition': overall_condition,
                'model_info': self.model_info,
                'enhanced_analysis': True,
                'roboflow_integration': roboflow_results is not None,
                'roboflow_recommendations': enhanced_recommendations
            }
    
    def _calculate_overall_condition(self, predictions):
        """Расчет общего состояния автомобиля на основе всех параметров"""
        # Весовые коэффициенты для разных параметров
        weights = {
            'cleanliness': 0.15,
            'damage': 0.30,
            'paint_condition': 0.20,
            'body_condition': 0.30,
            'age_category': 0.05
        }
        
        # Нормализация оценок (0-1, где 1 - лучшее состояние)
        normalized_scores = {
            'cleanliness': (3 - predictions['cleanliness']['prediction_index']) / 3,
            'damage': (4 - predictions['damage']['prediction_index']) / 4,
            'paint_condition': (3 - predictions['paint_condition']['prediction_index']) / 3,
            'body_condition': (4 - predictions['body_condition']['prediction_index']) / 4,
            'age_category': max(0, (2 - abs(predictions['age_category']['prediction_index'] - 1)) / 2)
        }
        
        # Взвешенная оценка
        weighted_score = sum(
            normalized_scores[param] * weights[param] 
            for param in weights.keys()
        )
        
        # Определение категории состояния
        if weighted_score >= 0.8:
            return 'Отличное состояние'
        elif weighted_score >= 0.6:
            return 'Хорошее состояние'
        elif weighted_score >= 0.4:
            return 'Удовлетворительное состояние'
        elif weighted_score >= 0.2:
            return 'Плохое состояние'
        else:
            return 'Критическое состояние'
    
    def _enhance_damage_prediction(self, original_class, original_confidence, roboflow_results):
        """Enhance damage prediction using Roboflow results"""
        damage_count = roboflow_results.get('damage_count', 0)
        roboflow_severity = roboflow_results.get('damage_severity', 'unknown')
        roboflow_confidence = roboflow_results.get('average_confidence', 0)
        
        # Map Roboflow severity to our damage classes
        # Our classes: ['отличное', 'хорошее', 'царапины', 'вмятины', 'серьезные повреждения']
        severity_mapping = {
            'none': 0,      # отличное
            'minor': 2,     # царапины
            'moderate': 3,  # вмятины
            'significant': 4, # серьезные повреждения
            'severe': 4     # серьезные повреждения
        }
        
        if damage_count == 0:
            enhanced_class = 0  # отличное
            enhanced_confidence = max(original_confidence, 0.8)
        elif roboflow_severity in severity_mapping:
            roboflow_class = severity_mapping[roboflow_severity]
            # Blend original and Roboflow predictions
            if roboflow_confidence > 0.7:
                enhanced_class = roboflow_class
                enhanced_confidence = min(0.95, (original_confidence + roboflow_confidence) / 2)
            else:
                # Use weighted average
                weight_roboflow = roboflow_confidence
                weight_original = 1 - weight_roboflow
                enhanced_class = int(round(original_class * weight_original + roboflow_class * weight_roboflow))
                enhanced_confidence = original_confidence
        else:
            enhanced_class = original_class
            enhanced_confidence = original_confidence
        
        # Ensure class is within valid range
        enhanced_class = max(0, min(4, enhanced_class))
        
        return {
            'class': enhanced_class,
            'confidence': enhanced_confidence
        }
    
    def get_detailed_recommendations(self, predictions):
        """Получение детальных рекомендаций на основе анализа"""
        recommendations = []
        
        # Add Roboflow recommendations if available
        if 'damage' in predictions and 'roboflow_data' in predictions['damage']:
            roboflow_data = predictions['damage']['roboflow_data']
            if roboflow_data.get('roboflow_available'):
                recommendations.append("🔍 Анализ повреждений с использованием ИИ Roboflow:")
                damage_count = roboflow_data.get('damage_count', 0)
                if damage_count > 0:
                    damage_types = roboflow_data.get('damage_types', [])
                    severity = roboflow_data.get('damage_severity', 'unknown')
                    recommendations.append(f"  • Обнаружено повреждений: {damage_count}")
                    if damage_types:
                        recommendations.append(f"  • Типы повреждений: {', '.join(damage_types)}")
                    recommendations.append(f"  • Уровень серьезности: {severity}")
                else:
                    recommendations.append("  • Видимые повреждения не обнаружены")
                recommendations.append("")  # Empty line for separation
        
        # Рекомендации по чистоте
        cleanliness_idx = predictions['cleanliness']['prediction_index']
        if cleanliness_idx >= 2:  # грязный или очень грязный
            if cleanliness_idx == 3:
                recommendations.append("🚿 Срочно необходима тщательная мойка автомобиля")
            else:
                recommendations.append("🧽 Рекомендуется помыть автомобиль")
        
        # Рекомендации по повреждениям
        damage_idx = predictions['damage']['prediction_index']
        if damage_idx >= 2:  # есть повреждения
            if damage_idx == 4:  # серьезные повреждения
                recommendations.append("🚨 Требуется срочный ремонт серьезных повреждений")
                recommendations.append("🏥 Обратитесь к специалисту по кузовному ремонту")
            elif damage_idx == 3:  # вмятины
                recommendations.append("🔧 Необходим ремонт вмятин")
            else:  # царапины
                recommendations.append("✨ Рекомендуется устранить царапины")
        
        # Рекомендации по краске
        paint_idx = predictions['paint_condition']['prediction_index']
        if paint_idx >= 2:
            if paint_idx == 3:
                recommendations.append("🎨 Требуется восстановление лакокрасочного покрытия")
            else:
                recommendations.append("☀️ Рекомендуется полировка кузова")
        
        # Рекомендации по состоянию кузова
        body_idx = predictions['body_condition']['prediction_index']
        if body_idx >= 2:
            if body_idx >= 4:
                recommendations.append("🚨 Критическое состояние кузова - требуется капитальный ремонт")
            elif body_idx == 3:
                recommendations.append("🔧 Плохое состояние кузова - необходим серьезный ремонт")
            else:
                recommendations.append("🛠️ Рекомендуется ремонт кузова")
        
        # Рекомендации по возрасту
        age_idx = predictions['age_category']['prediction_index']
        if age_idx == 3:  # винтажный
            recommendations.append("🏛️ Винтажный автомобиль - требует специального ухода")
        elif age_idx == 2:  # старый
            recommendations.append("📅 Возрастной автомобиль - усиленное внимание к техсостоянию")
        
        if not recommendations:
            recommendations.append("✅ Автомобиль в отличном состоянии")
            recommendations.append("🛡️ Поддерживайте текущий уровень ухода")
        
        return recommendations
    
    def get_model_info(self):
        """Получение информации о модели"""
        return {
            'loaded': self.model_loaded,
            'device': str(self.device),
            'info': self.model_info,
            'architecture': 'EnhancedCarConditionModel',
            'tasks': list(self.model.num_classes.keys()) if self.model else [],
            'total_classes': sum(self.model.num_classes.values()) if self.model else 0
        }

# Функция для создания демо-модели
def create_enhanced_demo_model():
    """Создание демо-версии расширенной модели"""
    model = EnhancedCarConditionModel()
    
    # Инициализация весов
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    return model

if __name__ == "__main__":
    print("🚗 Тестирование расширенной модели Jolyn Bolsyn")
    print("="*60)
    
    # Создание предиктора
    predictor = EnhancedCarPredictor()
    
    print(f"Информация о модели: {predictor.get_model_info()}")
    
    if predictor.model:
        print(f"\nПараметры классификации:")
        for task, labels in predictor.model.class_labels.items():
            print(f"  {task}: {len(labels)} классов - {labels}")
    
    print("\n✅ Расширенная модель готова к использованию")
    print("🎯 Поддерживается многоклассовая классификация по 5 параметрам")
    print("📊 Общее количество классов: 22")