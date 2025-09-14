#!/usr/bin/env python3
"""
Обучение улучшенной модели с расширенным датасетом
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
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class EnhancedCarDataset(Dataset):
    """Датасет для обучения на расширенных данных"""
    
    def __init__(self, annotations_df, data_root, transform=None, split='train'):
        self.annotations = annotations_df[annotations_df['split'] == split].reset_index(drop=True)
        self.data_root = data_root
        self.transform = transform
        self.split = split
        
        logger.info(f"Загружен {split} датасет: {len(self.annotations)} изображений")
        
    def __len__(self):
        return len(self.annotations)
        
    def __getitem__(self, idx):
        row = self.annotations.iloc[idx]
        
        # Загрузка изображения
        img_path = os.path.join(self.data_root, row['split'], row['filename'])
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            logger.warning(f"Ошибка загрузки {img_path}: {e}")
            # Создание пустого изображения в случае ошибки
            image = Image.new('RGB', (224, 224), color=(128, 128, 128))
            
        if self.transform:
            image = self.transform(image)
            
        # Метки
        cleanliness_label = torch.tensor(row['cleanliness_label'], dtype=torch.long)
        damage_label = torch.tensor(row['damage_label'], dtype=torch.long)
        
        return image, cleanliness_label, damage_label

class AdvancedCarConditionModel(nn.Module):
    """Продвинутая модель с attention механизмами и улучшенной архитектурой"""
    
    def __init__(self, num_classes_cleanliness=2, num_classes_damage=2, backbone='efficientnet'):
        super(AdvancedCarConditionModel, self).__init__()
        
        # Выбор backbone
        if backbone == 'efficientnet':
            self.backbone = models.efficientnet_b3(pretrained=True)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
        elif backbone == 'resnet':
            self.backbone = models.resnet101(pretrained=True)
            num_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        else:
            raise ValueError(f"Неподдерживаемый backbone: {backbone}")
            
        # Заморозка ранних слоев
        self._freeze_early_layers()
        
        # Улучшенный feature extractor с residual connections
        self.feature_extractor = nn.Sequential(
            nn.Linear(num_features, 2048),
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            
            nn.Linear(2048, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )
        
        # Attention механизм
        self.attention = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        
        # Специализированные головы для каждой задачи
        self.cleanliness_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes_cleanliness)
        )
        
        self.damage_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes_damage)
        )
        
        # Инициализация весов
        self._initialize_weights()
        
    def _freeze_early_layers(self):
        """Заморозка ранних слоев для transfer learning"""
        for param in list(self.backbone.parameters())[:50]:
            param.requires_grad = False
            
    def _initialize_weights(self):
        """Инициализация весов новых слоев"""
        for m in [self.feature_extractor, self.cleanliness_head, self.damage_head]:
            for layer in m.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight, mode='fan_out', nonlinearity='relu')
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)
                elif isinstance(layer, nn.BatchNorm1d):
                    nn.init.constant_(layer.weight, 1)
                    nn.init.constant_(layer.bias, 0)
                    
    def forward(self, x):
        # Извлечение признаков
        features = self.backbone(x)
        features = self.feature_extractor(features)
        
        # Применение attention (добавляем размерность для sequence)
        features_seq = features.unsqueeze(1)  # [batch, 1, 512]
        attended_features, _ = self.attention(features_seq, features_seq, features_seq)
        attended_features = attended_features.squeeze(1)  # [batch, 512]
        
        # Комбинирование оригинальных и attention признаков
        combined_features = features + attended_features
        
        # Предсказания
        cleanliness_output = self.cleanliness_head(combined_features)
        damage_output = self.damage_head(combined_features)
        
        return cleanliness_output, damage_output

class FocalLoss(nn.Module):
    """Focal Loss для работы с несбалансированными данными"""
    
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

class EnhancedModelTrainer:
    """Тренер для улучшенной модели"""
    
    def __init__(self, data_dir='./data'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.data_dir = data_dir
        
        logger.info(f"Используется устройство: {self.device}")
        
        # Создание директорий
        os.makedirs('./models', exist_ok=True)
        os.makedirs('./results', exist_ok=True)
        
        # История обучения
        self.training_history = {
            'train_loss': [], 'val_loss': [],
            'train_acc_clean': [], 'val_acc_clean': [],
            'train_acc_damage': [], 'val_acc_damage': [],
            'learning_rates': []
        }
        
    def get_transforms(self):
        """Получение трансформаций для данных"""
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
        
    def load_data(self):
        """Загрузка данных"""
        # Проверка наличия расширенного датасета
        enhanced_annotations = os.path.join(self.data_dir, 'annotations', 'enhanced_dataset_annotations.csv')
        
        if os.path.exists(enhanced_annotations):
            logger.info("Загрузка расширенного датасета")
            df = pd.read_csv(enhanced_annotations)
        else:
            logger.info("Расширенный датасет не найден, используется базовый")
            df = pd.read_csv(os.path.join(self.data_dir, 'annotations', 'dataset_annotations.csv'))
            
        train_transform, val_transform = self.get_transforms()
        
        train_dataset = EnhancedCarDataset(df, self.data_dir, train_transform, 'train')
        val_dataset = EnhancedCarDataset(df, self.data_dir, val_transform, 'val')
        test_dataset = EnhancedCarDataset(df, self.data_dir, val_transform, 'test')
        
        return train_dataset, val_dataset, test_dataset
        
    def train_epoch(self, model, dataloader, optimizer, criterion_clean, criterion_damage):
        """Обучение одной эпохи"""
        model.train()
        total_loss = 0.0
        correct_clean = 0
        correct_damage = 0
        total_samples = 0
        
        pbar = tqdm(dataloader, desc='Training')
        
        for images, clean_labels, damage_labels in pbar:
            images = images.to(self.device)
            clean_labels = clean_labels.to(self.device)
            damage_labels = damage_labels.to(self.device)
            
            optimizer.zero_grad()
            
            # Forward pass
            clean_outputs, damage_outputs = model(images)
            
            # Вычисление потерь
            loss_clean = criterion_clean(clean_outputs, clean_labels)
            loss_damage = criterion_damage(damage_outputs, damage_labels)
            total_loss_batch = loss_clean + loss_damage
            
            # Backward pass
            total_loss_batch.backward()
            
            # Gradient clipping для стабильности
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # Статистика
            total_loss += total_loss_batch.item()
            
            _, clean_pred = torch.max(clean_outputs, 1)
            _, damage_pred = torch.max(damage_outputs, 1)
            
            correct_clean += (clean_pred == clean_labels).sum().item()
            correct_damage += (damage_pred == damage_labels).sum().item()
            total_samples += images.size(0)
            
            # Обновление прогресс-бара
            pbar.set_postfix({
                'Loss': f'{total_loss_batch.item():.4f}',
                'Clean Acc': f'{correct_clean/total_samples:.4f}',
                'Damage Acc': f'{correct_damage/total_samples:.4f}'
            })
            
        return {
            'loss': total_loss / len(dataloader),
            'acc_clean': correct_clean / total_samples,
            'acc_damage': correct_damage / total_samples
        }
        
    def validate_epoch(self, model, dataloader, criterion_clean, criterion_damage):
        """Валидация одной эпохи"""
        model.eval()
        total_loss = 0.0
        correct_clean = 0
        correct_damage = 0
        total_samples = 0
        
        with torch.no_grad():
            for images, clean_labels, damage_labels in tqdm(dataloader, desc='Validation'):
                images = images.to(self.device)
                clean_labels = clean_labels.to(self.device)
                damage_labels = damage_labels.to(self.device)
                
                clean_outputs, damage_outputs = model(images)
                
                loss_clean = criterion_clean(clean_outputs, clean_labels)
                loss_damage = criterion_damage(damage_outputs, damage_labels)
                total_loss += (loss_clean + loss_damage).item()
                
                _, clean_pred = torch.max(clean_outputs, 1)
                _, damage_pred = torch.max(damage_outputs, 1)
                
                correct_clean += (clean_pred == clean_labels).sum().item()
                correct_damage += (damage_pred == damage_labels).sum().item()
                total_samples += images.size(0)
                
        return {
            'loss': total_loss / len(dataloader),
            'acc_clean': correct_clean / total_samples,
            'acc_damage': correct_damage / total_samples
        }
        
    def train_model(self, epochs=50, batch_size=16, learning_rate=0.001, backbone='efficientnet'):
        """Основная функция обучения"""
        logger.info("Начало обучения улучшенной модели")
        
        # Загрузка данных
        train_dataset, val_dataset, test_dataset = self.load_data()
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Инициализация модели
        model = AdvancedCarConditionModel(backbone=backbone).to(self.device)
        
        # Функции потерь
        criterion_clean = FocalLoss(alpha=1, gamma=2)
        criterion_damage = FocalLoss(alpha=1, gamma=2)
        
        # Оптимизатор с разными learning rates
        backbone_params = list(model.backbone.parameters())
        other_params = (
            list(model.feature_extractor.parameters()) +
            list(model.cleanliness_head.parameters()) +
            list(model.damage_head.parameters()) +
            list(model.attention.parameters())
        )
        
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': learning_rate * 0.1},
            {'params': other_params, 'lr': learning_rate}
        ], weight_decay=1e-4)
        
        # Планировщик
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=learning_rate, epochs=epochs, 
            steps_per_epoch=len(train_loader), pct_start=0.3
        )
        
        # Early stopping
        best_val_loss = float('inf')
        patience = 15
        patience_counter = 0
        
        logger.info(f"Параметры обучения:")
        logger.info(f"  Эпохи: {epochs}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Learning rate: {learning_rate}")
        logger.info(f"  Backbone: {backbone}")
        logger.info(f"  Размер train: {len(train_dataset)}")
        logger.info(f"  Размер val: {len(val_dataset)}")
        
        for epoch in range(epochs):
            print(f"\nЭпоха {epoch+1}/{epochs}")
            print("-" * 50)
            
            # Обучение
            train_metrics = self.train_epoch(model, train_loader, optimizer, criterion_clean, criterion_damage)
            
            # Валидация
            val_metrics = self.validate_epoch(model, val_loader, criterion_clean, criterion_damage)
            
            # Обновление learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            # Сохранение метрик
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['train_acc_clean'].append(train_metrics['acc_clean'])
            self.training_history['val_acc_clean'].append(val_metrics['acc_clean'])
            self.training_history['train_acc_damage'].append(train_metrics['acc_damage'])
            self.training_history['val_acc_damage'].append(val_metrics['acc_damage'])
            self.training_history['learning_rates'].append(current_lr)
            
            # Вывод метрик
            print(f"Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}")
            print(f"Train Clean Acc: {train_metrics['acc_clean']:.4f}, Val Clean Acc: {val_metrics['acc_clean']:.4f}")
            print(f"Train Damage Acc: {train_metrics['acc_damage']:.4f}, Val Damage Acc: {val_metrics['acc_damage']:.4f}")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Сохранение лучшей модели
            if val_metrics['loss'] < best_val_loss:
                best_val_loss = val_metrics['loss']
                patience_counter = 0
                
                # Сохранение модели
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_val_loss': best_val_loss,
                    'train_metrics': train_metrics,
                    'val_metrics': val_metrics,
                    'training_history': self.training_history
                }, './models/enhanced_car_condition_model.pth')
                
                print(f"✅ Модель сохранена (Val Loss: {best_val_loss:.4f})")
            else:
                patience_counter += 1
                
            # Early stopping
            if patience_counter >= patience:
                print(f"\n⏹️ Early stopping на эпохе {epoch+1}")
                break
                
            # Обновление scheduler
            for _ in range(len(train_loader)):
                scheduler.step()
                
        # Тестирование финальной модели
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        test_metrics = self.validate_epoch(model, test_loader, criterion_clean, criterion_damage)
        
        logger.info(f"\n🎯 Финальные результаты:")
        logger.info(f"  Test Loss: {test_metrics['loss']:.4f}")
        logger.info(f"  Test Clean Accuracy: {test_metrics['acc_clean']:.4f}")
        logger.info(f"  Test Damage Accuracy: {test_metrics['acc_damage']:.4f}")
        logger.info(f"  Overall Accuracy: {(test_metrics['acc_clean'] + test_metrics['acc_damage']) / 2:.4f}")
        
        return model, self.training_history, test_metrics
        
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
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('./results/enhanced_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Графики сохранены в ./results/enhanced_training_history.png")

def main():
    """Основная функция"""
    print("🚀 Обучение улучшенной модели Jolyn Bolsyn")
    print("="*60)
    
    # Проверка наличия данных
    if not os.path.exists('./data/annotations'):
        print("❌ Данные не найдены. Сначала запустите:")
        print("   python create_enhanced_dataset.py")
        return
        
    # Инициализация тренера
    trainer = EnhancedModelTrainer()
    
    # Обучение модели
    model, history, test_metrics = trainer.train_model(
        epochs=40,
        batch_size=16,
        learning_rate=0.001,
        backbone='efficientnet'
    )
    
    # Построение графиков
    trainer.plot_training_history()
    
    print("\n" + "="*60)
    print("✅ ОБУЧЕНИЕ УЛУЧШЕННОЙ МОДЕЛИ ЗАВЕРШЕНО")
    print("="*60)
    print(f"🎯 Итоговая точность: {(test_metrics['acc_clean'] + test_metrics['acc_damage']) / 2:.4f}")
    print(f"📁 Модель сохранена: ./models/enhanced_car_condition_model.pth")
    print(f"📊 Результаты: ./results/")
    print("\n🚀 Следующий шаг: интеграция с веб-приложением")
    
if __name__ == "__main__":
    main()