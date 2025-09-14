#!/usr/bin/env python3
"""
Обучение полноценной ML модели на реальных данных
Для системы определения состояния автомобилей Jolyn Bolsyn
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
import numpy as np
from PIL import Image
import os
import json
import yaml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CarConditionDataset(Dataset):
    """Датасет для обучения модели классификации состояния автомобилей"""
    
    def __init__(self, annotations_df, data_root, transform=None, split='train'):
        self.annotations = annotations_df[annotations_df['split'] == split].reset_index(drop=True)
        self.data_root = data_root
        self.transform = transform
        self.split = split
        
        logger.info(f"Инициализирован {split} датасет с {len(self.annotations)} изображениями")
    
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        
        # Загрузка изображения
        img_path = os.path.join(self.data_root, row['image_path'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Ошибка загрузки {img_path}: {e}")
            # Создаем пустое изображение в случае ошибки
            image = Image.new('RGB', (224, 224), color='gray')
        
        if self.transform:
            image = self.transform(image)
        
        # Метки классов
        cleanliness_label = torch.tensor(row['cleanliness_label'], dtype=torch.long)
        damage_label = torch.tensor(row['damage_label'], dtype=torch.long)
        
        return {
            'image': image,
            'cleanliness': cleanliness_label,
            'damage': damage_label,
            'filename': row['filename']
        }

class ImprovedCarConditionModel(nn.Module):
    """Улучшенная модель для классификации состояния автомобилей"""
    
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2, backbone='resnet50'):
        super(ImprovedCarConditionModel, self).__init__()
        
        # Выбор backbone модели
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
        
        # Заморозка ранних слоев для transfer learning
        self._freeze_early_layers()
        
        # Общий слой признаков с dropout и batch normalization
        self.feature_extractor = nn.Sequential(
            nn.Linear(num_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # Отдельные головы для каждой задачи с attention механизмом
        self.cleanliness_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes_cleanliness)
        )
        
        self.damage_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes_damage)
        )
        
        # Attention механизм для взвешивания признаков
        self.attention = nn.Sequential(
            nn.Linear(512, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def _freeze_early_layers(self):
        """Заморозка ранних слоев для transfer learning"""
        # Заморозим первые 60% параметров
        total_params = list(self.backbone.parameters())
        freeze_until = int(len(total_params) * 0.6)
        
        for i, param in enumerate(total_params):
            if i < freeze_until:
                param.requires_grad = False
    
    def forward(self, x):
        # Извлечение признаков через backbone
        backbone_features = self.backbone(x)
        
        # Общие признаки
        shared_features = self.feature_extractor(backbone_features)
        
        # Attention механизм
        attention_weights = self.attention(shared_features)
        attended_features = shared_features * attention_weights
        
        # Предсказания для каждой задачи
        cleanliness_output = self.cleanliness_head(attended_features)
        damage_output = self.damage_head(attended_features)
        
        return cleanliness_output, damage_output

class FocalLoss(nn.Module):
    """Focal Loss для работы с несбалансированными классами"""
    
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = nn.CrossEntropyLoss(reduction='none')(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CarConditionTrainer:
    """Тренер для обучения модели классификации состояния автомобилей"""
    
    def __init__(self, config_path='../data/data_config.yaml'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Используется устройство: {self.device}")
        
        # Загрузка конфигурации
        self.config = self._load_config(config_path)
        
        # Создание директорий
        os.makedirs('../models', exist_ok=True)
        os.makedirs('../logs', exist_ok=True)
        os.makedirs('../results', exist_ok=True)
        
        # Инициализация метрик
        self.training_history = {
            'train_loss': [], 'val_loss': [],
            'train_acc_clean': [], 'val_acc_clean': [],
            'train_acc_damage': [], 'val_acc_damage': [],
            'learning_rates': []
        }
    
    def _load_config(self, config_path):
        """Загрузка конфигурации"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"Конфигурация загружена из {config_path}")
            return config
        except FileNotFoundError:
            logger.warning(f"Конфигурация не найдена: {config_path}. Используются значения по умолчанию.")
            return self._get_default_config()
    
    def _get_default_config(self):
        """Конфигурация по умолчанию"""
        return {
            'dataset': {'name': 'car_condition_dataset'},
            'classes': {
                'cleanliness': {'0': 'clean', '1': 'dirty'},
                'damage': {'0': 'intact', '1': 'damaged'}
            },
            'paths': {
                'annotations': '../data/annotations',
                'train': '../data/train',
                'val': '../data/val',
                'test': '../data/test'
            },
            'preprocessing': {
                'image_size': [224, 224],
                'normalization': {
                    'mean': [0.485, 0.456, 0.406],
                    'std': [0.229, 0.224, 0.225]
                }
            }
        }
    
    def get_transforms(self):
        """Получение трансформаций для данных"""
        img_size = self.config['preprocessing']['image_size']
        norm_mean = self.config['preprocessing']['normalization']['mean']
        norm_std = self.config['preprocessing']['normalization']['std']
        
        train_transform = transforms.Compose([
            transforms.Resize((img_size[0] + 32, img_size[1] + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
            transforms.RandomErasing(p=0.1)
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std)
        ])
        
        return train_transform, val_transform
    
    def load_data(self):
        """Загрузка данных"""
        annotations_path = os.path.join(self.config['paths']['annotations'], 'dataset_annotations.csv')
        
        if not os.path.exists(annotations_path):
            logger.error(f"Файл аннотаций не найден: {annotations_path}")
            raise FileNotFoundError(f"Запустите сначала скрипт загрузки данных")
        
        df = pd.read_csv(annotations_path)
        logger.info(f"Загружено {len(df)} аннотаций")
        
        # Получение трансформаций
        train_transform, val_transform = self.get_transforms()
        
        # Создание датасетов
        train_dataset = CarConditionDataset(
            df, '../data', transform=train_transform, split='train'
        )
        val_dataset = CarConditionDataset(
            df, '../data', transform=val_transform, split='val'
        )
        test_dataset = CarConditionDataset(
            df, '../data', transform=val_transform, split='test'
        )
        
        return train_dataset, val_dataset, test_dataset
    
    def train_model(self, epochs=50, batch_size=32, learning_rate=0.001, backbone='resnet50'):
        """Обучение модели"""
        logger.info("Начало обучения модели")
        
        # Загрузка данных
        train_dataset, val_dataset, test_dataset = self.load_data()
        
        # Создание DataLoader'ов
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, 
            num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            num_workers=4, pin_memory=True
        )
        
        # Инициализация модели
        model = ImprovedCarConditionModel(backbone=backbone).to(self.device)
        
        # Функции потерь
        criterion_cleanliness = FocalLoss(alpha=1, gamma=2)
        criterion_damage = FocalLoss(alpha=1, gamma=2)
        
        # Оптимизатор с разными learning rates для разных частей модели
        backbone_params = list(model.backbone.parameters())
        head_params = list(model.feature_extractor.parameters()) + \
                     list(model.cleanliness_head.parameters()) + \
                     list(model.damage_head.parameters()) + \
                     list(model.attention.parameters())
        
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': learning_rate * 0.1},
            {'params': head_params, 'lr': learning_rate}
        ], weight_decay=1e-4)
        
        # Планировщик learning rate
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-6
        )
        
        # Early stopping
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        logger.info(f"Параметры обучения:")
        logger.info(f"  Эпохи: {epochs}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Learning rate: {learning_rate}")
        logger.info(f"  Backbone: {backbone}")
        
        for epoch in range(epochs):
            # Обучение
            train_metrics = self._train_epoch(model, train_loader, optimizer, 
                                            criterion_cleanliness, criterion_damage)
            
            # Валидация
            val_metrics = self._validate_epoch(model, val_loader, 
                                             criterion_cleanliness, criterion_damage)
            
            # Обновление learning rate
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # Сохранение метрик
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['train_acc_clean'].append(train_metrics['acc_clean'])
            self.training_history['val_acc_clean'].append(val_metrics['acc_clean'])
            self.training_history['train_acc_damage'].append(train_metrics['acc_damage'])
            self.training_history['val_acc_damage'].append(val_metrics['acc_damage'])
            self.training_history['learning_rates'].append(current_lr)
            
            # Логирование
            logger.info(
                f"Epoch {epoch+1}/{epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Train Acc (C/D): {train_metrics['acc_clean']:.3f}/{train_metrics['acc_damage']:.3f} | "
                f"Val Acc (C/D): {val_metrics['acc_clean']:.3f}/{val_metrics['acc_damage']:.3f} | "
                f"LR: {current_lr:.2e}"
            )
            
            # Early stopping и сохранение лучшей модели
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                
                # Сохранение лучшей модели
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_val_loss': best_val_loss,
                    'config': self.config,
                    'training_history': self.training_history
                }, '../models/best_car_condition_model.pth')
                
                logger.info(f"Сохранена лучшая модель (val_loss: {best_val_loss:.4f})")
            else:
                patience_counter += 1
            
            # Проверка early stopping
            if patience_counter >= patience:
                logger.info(f"Early stopping на эпохе {epoch+1}")
                break
        
        # Сохранение финальной модели
        torch.save({
            'epoch': epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'training_history': self.training_history,
            'config': self.config
        }, '../models/final_car_condition_model.pth')
        
        logger.info("Обучение завершено")
        
        # Тестирование на тестовом наборе
        test_metrics = self._test_model(model, test_dataset)
        
        return model, self.training_history, test_metrics
    
    def _train_epoch(self, model, train_loader, optimizer, criterion_clean, criterion_damage):
        """Обучение на одной эпохе"""
        model.train()
        total_loss = 0
        correct_clean = 0
        correct_damage = 0
        total_samples = 0
        
        pbar = tqdm(train_loader, desc="Training")
        for batch in pbar:
            images = batch['image'].to(self.device)
            clean_labels = batch['cleanliness'].to(self.device)
            damage_labels = batch['damage'].to(self.device)
            
            optimizer.zero_grad()
            
            # Прямой проход
            clean_outputs, damage_outputs = model(images)
            
            # Вычисление потерь
            loss_clean = criterion_clean(clean_outputs, clean_labels)
            loss_damage = criterion_damage(damage_outputs, damage_labels)
            total_loss_batch = loss_clean + loss_damage
            
            # Обратный проход
            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Статистика
            total_loss += total_loss_batch.item()
            _, predicted_clean = torch.max(clean_outputs.data, 1)
            _, predicted_damage = torch.max(damage_outputs.data, 1)
            
            total_samples += clean_labels.size(0)
            correct_clean += (predicted_clean == clean_labels).sum().item()
            correct_damage += (predicted_damage == damage_labels).sum().item()
            
            # Обновление прогресс-бара
            pbar.set_postfix({
                'Loss': f'{total_loss_batch.item():.4f}',
                'Acc_C': f'{correct_clean/total_samples:.3f}',
                'Acc_D': f'{correct_damage/total_samples:.3f}'
            })
        
        return {
            'loss': total_loss / len(train_loader),
            'acc_clean': correct_clean / total_samples,
            'acc_damage': correct_damage / total_samples
        }
    
    def _validate_epoch(self, model, val_loader, criterion_clean, criterion_damage):
        """Валидация на одной эпохе"""
        model.eval()
        total_loss = 0
        correct_clean = 0
        correct_damage = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(self.device)
                clean_labels = batch['cleanliness'].to(self.device)
                damage_labels = batch['damage'].to(self.device)
                
                clean_outputs, damage_outputs = model(images)
                
                loss_clean = criterion_clean(clean_outputs, clean_labels)
                loss_damage = criterion_damage(damage_outputs, damage_labels)
                total_loss += (loss_clean + loss_damage).item()
                
                _, predicted_clean = torch.max(clean_outputs.data, 1)
                _, predicted_damage = torch.max(damage_outputs.data, 1)
                
                total_samples += clean_labels.size(0)
                correct_clean += (predicted_clean == clean_labels).sum().item()
                correct_damage += (predicted_damage == damage_labels).sum().item()
        
        return {
            'loss': total_loss / len(val_loader),
            'acc_clean': correct_clean / total_samples,
            'acc_damage': correct_damage / total_samples
        }
    
    def _test_model(self, model, test_dataset):
        """Тестирование модели"""
        logger.info("Тестирование модели на тестовом наборе")
        
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        
        model.eval()
        all_clean_preds = []
        all_clean_labels = []
        all_damage_preds = []
        all_damage_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Testing"):
                images = batch['image'].to(self.device)
                clean_labels = batch['cleanliness'].to(self.device)
                damage_labels = batch['damage'].to(self.device)
                
                clean_outputs, damage_outputs = model(images)
                
                _, predicted_clean = torch.max(clean_outputs.data, 1)
                _, predicted_damage = torch.max(damage_outputs.data, 1)
                
                all_clean_preds.extend(predicted_clean.cpu().numpy())
                all_clean_labels.extend(clean_labels.cpu().numpy())
                all_damage_preds.extend(predicted_damage.cpu().numpy())
                all_damage_labels.extend(damage_labels.cpu().numpy())
        
        # Вычисление метрик
        clean_acc = accuracy_score(all_clean_labels, all_clean_preds)
        damage_acc = accuracy_score(all_damage_labels, all_damage_preds)
        clean_f1 = f1_score(all_clean_labels, all_clean_preds, average='weighted')
        damage_f1 = f1_score(all_damage_labels, all_damage_preds, average='weighted')
        
        test_metrics = {
            'clean_accuracy': clean_acc,
            'damage_accuracy': damage_acc,
            'clean_f1': clean_f1,
            'damage_f1': damage_f1,
            'overall_accuracy': (clean_acc + damage_acc) / 2
        }
        
        logger.info(f"Результаты тестирования:")
        logger.info(f"  Точность (чистота): {clean_acc:.4f}")
        logger.info(f"  Точность (повреждения): {damage_acc:.4f}")
        logger.info(f"  F1-score (чистота): {clean_f1:.4f}")
        logger.info(f"  F1-score (повреждения): {damage_f1:.4f}")
        logger.info(f"  Общая точность: {test_metrics['overall_accuracy']:.4f}")
        
        # Сохранение отчета
        with open('../results/test_results.json', 'w', encoding='utf-8') as f:
            json.dump(test_metrics, f, indent=2, ensure_ascii=False)
        
        return test_metrics
    
    def plot_training_history(self):
        """Построение графиков обучения"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # График потерь
        axes[0, 0].plot(self.training_history['train_loss'], label='Train Loss', color='blue')
        axes[0, 0].plot(self.training_history['val_loss'], label='Val Loss', color='red')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # График точности (чистота)
        axes[0, 1].plot(self.training_history['train_acc_clean'], label='Train Acc (Clean)', color='blue')
        axes[0, 1].plot(self.training_history['val_acc_clean'], label='Val Acc (Clean)', color='red')
        axes[0, 1].set_title('Cleanliness Classification Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # График точности (повреждения)
        axes[1, 0].plot(self.training_history['train_acc_damage'], label='Train Acc (Damage)', color='blue')
        axes[1, 0].plot(self.training_history['val_acc_damage'], label='Val Acc (Damage)', color='red')
        axes[1, 0].set_title('Damage Classification Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # График learning rate
        axes[1, 1].plot(self.training_history['learning_rates'], color='green')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('../results/training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Графики обучения сохранены в ../results/training_history.png")

def main():
    """Основная функция для запуска обучения"""
    print("🚗 Обучение полноценной модели Jolyn Bolsyn")
    print("="*60)
    
    # Проверка наличия данных
    if not os.path.exists('../data/annotations/dataset_annotations.csv'):
        print("❌ Данные не найдены. Сначала запустите:")
        print("   python ../data/download_datasets.py")
        return
    
    # Инициализация тренера
    trainer = CarConditionTrainer()
    
    # Обучение модели
    model, history, test_metrics = trainer.train_model(
        epochs=30,
        batch_size=16,
        learning_rate=0.001,
        backbone='resnet50'
    )
    
    # Построение графиков
    trainer.plot_training_history()
    
    print("\n" + "="*60)
    print("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print("="*60)
    print(f"🎯 Итоговая точность: {test_metrics['overall_accuracy']:.4f}")
    print(f"📁 Модель сохранена: ../models/best_car_condition_model.pth")
    print(f"📊 Результаты: ../results/")
    print("\n🚀 Следующий шаг: интеграция с веб-приложением")

if __name__ == "__main__":
    main()