import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import pandas as pd
import numpy as np
from PIL import Image
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import requests
from car_condition_model import CarConditionClassifier

class CarConditionDataset(Dataset):
    """Датасет для обучения модели классификации состояния автомобилей"""
    
    def __init__(self, image_paths, cleanliness_labels, damage_labels, transform=None):
        self.image_paths = image_paths
        self.cleanliness_labels = cleanliness_labels
        self.damage_labels = damage_labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Загрузка изображения
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Ошибка загрузки изображения {image_path}: {e}")
            # Создаем пустое изображение в случае ошибки
            image = Image.new('RGB', (224, 224), color='black')
        
        if self.transform:
            image = self.transform(image)
        
        cleanliness_label = torch.tensor(self.cleanliness_labels[idx], dtype=torch.long)
        damage_label = torch.tensor(self.damage_labels[idx], dtype=torch.long)
        
        return image, cleanliness_label, damage_label

class CarConditionTrainer:
    """Класс для обучения модели классификации состояния автомобилей"""
    
    def __init__(self, data_dir='../data', model_save_path='../models'):
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Создание директорий
        os.makedirs(self.model_save_path, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Трансформации для обучения и валидации
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Инициализация тренера. Устройство: {self.device}")
    
    def download_roboflow_dataset(self, dataset_url, api_key=None):
        """Загрузка датасета с Roboflow (заглушка)"""
        print(f"Загрузка датасета с {dataset_url}")
        # В реальной реализации здесь был бы код для загрузки через Roboflow API
        # Для демо создаем синтетические данные
        return self.create_synthetic_dataset()
    
    def create_synthetic_dataset(self, num_samples=1000):
        """Создание синтетического датасета для демонстрации"""
        print("Создание синтетического датасета для демонстрации...")
        
        # Создаем синтетические изображения и метки
        image_paths = []
        cleanliness_labels = []
        damage_labels = []
        
        synthetic_dir = os.path.join(self.data_dir, 'synthetic')
        os.makedirs(synthetic_dir, exist_ok=True)
        
        for i in range(num_samples):
            # Создаем случайное изображение
            img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
            
            # Имитируем разные состояния автомобиля
            if i % 4 == 0:  # Чистый и целый
                cleanliness = 0  # Чистый
                damage = 0       # Целый
                # Делаем изображение ярче (чистый автомобиль)
                img = np.clip(img + 50, 0, 255).astype(np.uint8)
            elif i % 4 == 1:  # Грязный и целый
                cleanliness = 1  # Грязный
                damage = 0       # Целый
                # Делаем изображение темнее (грязный автомобиль)
                img = np.clip(img - 50, 0, 255).astype(np.uint8)
            elif i % 4 == 2:  # Чистый и битый
                cleanliness = 0  # Чистый
                damage = 1       # Битый
                # Добавляем "царапины" (случайные линии)
                for _ in range(5):
                    x1, y1 = np.random.randint(0, 224, 2)
                    x2, y2 = np.random.randint(0, 224, 2)
                    img[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)] = 0
            else:  # Грязный и битый
                cleanliness = 1  # Грязный
                damage = 1       # Битый
                # Комбинируем эффекты
                img = np.clip(img - 30, 0, 255).astype(np.uint8)
                for _ in range(3):
                    x1, y1 = np.random.randint(0, 224, 2)
                    x2, y2 = np.random.randint(0, 224, 2)
                    img[min(y1,y2):max(y1,y2), min(x1,x2):max(x1,x2)] = 0
            
            # Сохраняем изображение
            img_path = os.path.join(synthetic_dir, f'car_{i:04d}.jpg')
            Image.fromarray(img).save(img_path)
            
            image_paths.append(img_path)
            cleanliness_labels.append(cleanliness)
            damage_labels.append(damage)
        
        return image_paths, cleanliness_labels, damage_labels
    
    def prepare_data(self, image_paths, cleanliness_labels, damage_labels, test_size=0.2, val_size=0.1):
        """Подготовка данных для обучения"""
        # Разделение на train/test
        X_train, X_test, y_clean_train, y_clean_test, y_damage_train, y_damage_test = train_test_split(
            image_paths, cleanliness_labels, damage_labels, 
            test_size=test_size, random_state=42, stratify=cleanliness_labels
        )
        
        # Разделение train на train/val
        X_train, X_val, y_clean_train, y_clean_val, y_damage_train, y_damage_val = train_test_split(
            X_train, y_clean_train, y_damage_train,
            test_size=val_size/(1-test_size), random_state=42, stratify=y_clean_train
        )
        
        # Создание датасетов
        train_dataset = CarConditionDataset(X_train, y_clean_train, y_damage_train, self.train_transform)
        val_dataset = CarConditionDataset(X_val, y_clean_val, y_damage_val, self.val_transform)
        test_dataset = CarConditionDataset(X_test, y_clean_test, y_damage_test, self.val_transform)
        
        return train_dataset, val_dataset, test_dataset
    
    def train_model(self, train_dataset, val_dataset, epochs=50, batch_size=32, learning_rate=0.001):
        """Обучение модели"""
        # Создание DataLoader'ов
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        
        # Инициализация модели
        model = CarConditionClassifier().to(self.device)
        
        # Функции потерь для каждой задачи
        criterion_cleanliness = nn.CrossEntropyLoss()
        criterion_damage = nn.CrossEntropyLoss()
        
        # Оптимизатор
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
        
        # История обучения
        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        
        best_val_loss = float('inf')
        
        print("Начало обучения...")
        
        for epoch in range(epochs):
            # Обучение
            model.train()
            train_loss = 0.0
            train_correct_clean = 0
            train_correct_damage = 0
            train_total = 0
            
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
            for images, clean_labels, damage_labels in train_pbar:
                images = images.to(self.device)
                clean_labels = clean_labels.to(self.device)
                damage_labels = damage_labels.to(self.device)
                
                optimizer.zero_grad()
                
                # Прямой проход
                clean_outputs, damage_outputs = model(images)
                
                # Вычисление потерь
                loss_clean = criterion_cleanliness(clean_outputs, clean_labels)
                loss_damage = criterion_damage(damage_outputs, damage_labels)
                total_loss = loss_clean + loss_damage
                
                # Обратный проход
                total_loss.backward()
                optimizer.step()
                
                # Статистика
                train_loss += total_loss.item()
                _, predicted_clean = torch.max(clean_outputs.data, 1)
                _, predicted_damage = torch.max(damage_outputs.data, 1)
                
                train_total += clean_labels.size(0)
                train_correct_clean += (predicted_clean == clean_labels).sum().item()
                train_correct_damage += (predicted_damage == damage_labels).sum().item()
                
                train_pbar.set_postfix({
                    'Loss': f'{total_loss.item():.4f}',
                    'Clean Acc': f'{100.*train_correct_clean/train_total:.2f}%',
                    'Damage Acc': f'{100.*train_correct_damage/train_total:.2f}%'
                })
            
            # Валидация
            model.eval()
            val_loss = 0.0
            val_correct_clean = 0
            val_correct_damage = 0
            val_total = 0
            
            with torch.no_grad():
                for images, clean_labels, damage_labels in val_loader:
                    images = images.to(self.device)
                    clean_labels = clean_labels.to(self.device)
                    damage_labels = damage_labels.to(self.device)
                    
                    clean_outputs, damage_outputs = model(images)
                    
                    loss_clean = criterion_cleanliness(clean_outputs, clean_labels)
                    loss_damage = criterion_damage(damage_outputs, damage_labels)
                    total_loss = loss_clean + loss_damage
                    
                    val_loss += total_loss.item()
                    _, predicted_clean = torch.max(clean_outputs.data, 1)
                    _, predicted_damage = torch.max(damage_outputs.data, 1)
                    
                    val_total += clean_labels.size(0)
                    val_correct_clean += (predicted_clean == clean_labels).sum().item()
                    val_correct_damage += (predicted_damage == damage_labels).sum().item()
            
            # Вычисление средних значений
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_acc = (train_correct_clean + train_correct_damage) / (2 * train_total)
            val_acc = (val_correct_clean + val_correct_damage) / (2 * val_total)
            
            # Сохранение истории
            train_losses.append(avg_train_loss)
            val_losses.append(avg_val_loss)
            train_accuracies.append(train_acc)
            val_accuracies.append(val_acc)
            
            # Обновление learning rate
            scheduler.step()
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'  Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
            print(f'  Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}')
            print(f'  Clean Acc: Train {train_correct_clean/train_total:.4f}, Val {val_correct_clean/val_total:.4f}')
            print(f'  Damage Acc: Train {train_correct_damage/train_total:.4f}, Val {val_correct_damage/val_total:.4f}')
            
            # Сохранение лучшей модели
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': avg_train_loss,
                    'val_loss': avg_val_loss,
                    'train_acc': train_acc,
                    'val_acc': val_acc
                }, os.path.join(self.model_save_path, 'best_model.pth'))
                print(f'  Сохранена лучшая модель (val_loss: {best_val_loss:.4f})')
        
        # Сохранение финальной модели
        torch.save({
            'epoch': epochs,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_losses': train_losses,
            'val_losses': val_losses,
            'train_accuracies': train_accuracies,
            'val_accuracies': val_accuracies
        }, os.path.join(self.model_save_path, 'final_model.pth'))
        
        return model, train_losses, val_losses, train_accuracies, val_accuracies
    
    def plot_training_history(self, train_losses, val_losses, train_accuracies, val_accuracies):
        """Построение графиков обучения"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # График потерь
        ax1.plot(train_losses, label='Train Loss', color='blue')
        ax1.plot(val_losses, label='Validation Loss', color='red')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # График точности
        ax2.plot(train_accuracies, label='Train Accuracy', color='blue')
        ax2.plot(val_accuracies, label='Validation Accuracy', color='red')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_save_path, 'training_history.png'))
        plt.show()

def main():
    """Основная функция для запуска обучения"""
    trainer = CarConditionTrainer()
    
    # Загрузка или создание данных
    print("Подготовка данных...")
    image_paths, cleanliness_labels, damage_labels = trainer.create_synthetic_dataset(num_samples=1000)
    
    # Подготовка датасетов
    train_dataset, val_dataset, test_dataset = trainer.prepare_data(
        image_paths, cleanliness_labels, damage_labels
    )
    
    print(f"Размеры датасетов:")
    print(f"  Обучение: {len(train_dataset)}")
    print(f"  Валидация: {len(val_dataset)}")
    print(f"  Тестирование: {len(test_dataset)}")
    
    # Обучение модели
    model, train_losses, val_losses, train_accuracies, val_accuracies = trainer.train_model(
        train_dataset, val_dataset, epochs=20, batch_size=16
    )
    
    # Построение графиков
    trainer.plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
    
    print("Обучение завершено!")
    print(f"Модели сохранены в: {trainer.model_save_path}")

if __name__ == "__main__":
    main()