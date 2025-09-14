# 🚗 Руководство по интеграции датасетов Roboflow для Jolyn Bolsyn

## 📋 Доступные датасеты

### 1. Rust and Scratch Dataset
- **URL**: https://universe.roboflow.com/seva-at1qy/rust-and-scrach
- **Описание**: Профессиональный датасет с изображениями ржавчины и царапин на автомобилях
- **Классы**: `rust`, `scratch`, `clean`
- **Применение**: Идеально подходит для определения коррозии и поверхностных повреждений
- **Workspace**: `seva-at1qy`
- **Project**: `rust-and-scrach`

### 2. Car Scratch and Dent Dataset  
- **URL**: https://universe.roboflow.com/carpro/car-scratch-and-dent
- **Описание**: Профессиональный датасет с царапинами и вмятинами от CarPro
- **Классы**: `scratch`, `dent`, `clean`
- **Применение**: Классификация различных типов механических повреждений
- **Workspace**: `carpro`
- **Project**: `car-scratch-and-dent`

### 3. Car Scratch Dataset
- **URL**: https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs
- **Описание**: Специализированный датасет для детекции царапин
- **Классы**: `scratch`, `clean`
- **Применение**: Бинарная классификация наличия царапин
- **Workspace**: `project-kmnth`
- **Project**: `car-scratch-xgxzs`

## 🔧 Способы интеграции

### Вариант 1: Автоматическая загрузка через Roboflow Python SDK

#### Установка SDK:
```bash
pip install roboflow
```

#### Получение API ключа:
1. Зарегистрируйтесь на https://roboflow.com
2. Перейдите в Account Settings → API
3. Скопируйте ваш API ключ

#### Код для загрузки:
```python
from roboflow import Roboflow
import os

# Установите ваш API ключ
rf = Roboflow(api_key="YOUR_API_KEY_HERE")

# Загрузка датасета 1: Rust and Scratch
print("Загружаем Rust and Scratch Dataset...")
project1 = rf.workspace("seva-at1qy").project("rust-and-scrach")
dataset1 = project1.version(1).download("yolov8", location="./data/roboflow_datasets/rust_scratch")

# Загрузка датасета 2: Car Scratch and Dent
print("Загружаем Car Scratch and Dent Dataset...")
project2 = rf.workspace("carpro").project("car-scratch-and-dent")
dataset2 = project2.version(1).download("yolov8", location="./data/roboflow_datasets/car_damage")

# Загрузка датасета 3: Car Scratch
print("Загружаем Car Scratch Dataset...")
project3 = rf.workspace("project-kmnth").project("car-scratch-xgxzs")
dataset3 = project3.version(1).download("yolov8", location="./data/roboflow_datasets/car_scratch")

print("✅ Все датасеты успешно загружены!")
```

### Вариант 2: Ручная загрузка

1. **Перейдите по ссылкам датасетов:**
   - [Rust and Scratch Dataset](https://universe.roboflow.com/seva-at1qy/rust-and-scrach)
   - [Car Scratch and Dent Dataset](https://universe.roboflow.com/carpro/car-scratch-and-dent)
   - [Car Scratch Dataset](https://universe.roboflow.com/project-kmnth/car-scratch-xgxzs)

2. **Скачайте датасеты в формате YOLO или COCO**

3. **Разместите в структуре:**
   ```
   data/roboflow_datasets/
   ├── rust_scratch/
   │   ├── train/
   │   ├── valid/
   │   └── test/
   ├── car_damage/
   │   ├── train/
   │   ├── valid/
   │   └── test/
   └── car_scratch/
       ├── train/
       ├── valid/
       └── test/
   ```

### Вариант 3: Использование существующего скрипта

```bash
# Установите переменную окружения с API ключом
set ROBOFLOW_API_KEY=your_api_key_here

# Запустите скрипт загрузки
python data/download_datasets.py
```

## 🔄 Интеграция с моделью Jolyn Bolsyn

### Автоматическое преобразование классов:

Датасеты будут автоматически преобразованы в структуру проекта:

- **clean_intact**: изображения из класса `clean`
- **clean_damaged**: изображения из классов `scratch`, `dent` (чистые но поврежденные)
- **dirty_intact**: чистые изображения с добавленной "грязью" (аугментация)
- **dirty_damaged**: изображения из класса `rust` (грязные и поврежденные)

### Структура после интеграции:
```
data/
├── train/
│   ├── clean_intact/     # Чистые неповрежденные
│   ├── clean_damaged/    # Чистые поврежденные  
│   ├── dirty_intact/     # Грязные неповрежденные
│   └── dirty_damaged/    # Грязные поврежденные
├── val/
│   ├── clean_intact/
│   ├── clean_damaged/
│   ├── dirty_intact/
│   └── dirty_damaged/
└── test/
    ├── clean_intact/
    ├── clean_damaged/
    ├── dirty_intact/
    └── dirty_damaged/
```

## 🚀 Следующие шаги

### 1. Подготовка данных:
```bash
# Создайте структуру папок (уже создана)
mkdir -p data/roboflow_datasets

# Загрузите датасеты одним из способов выше
```

### 2. Обучение модели:
```bash
# Запустите обучение с новыми данными
python train_model.py

# Или используйте расширенную модель
python train_enhanced_model.py
```

### 3. Тестирование:
```bash
# Запустите веб-приложение
cd web_app
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

## 📊 Ожидаемые результаты

### Преимущества интеграции:
- **Увеличение точности**: Реальные данные вместо синтетических
- **Разнообразие**: Различные типы повреждений и условий съемки
- **Профессиональное качество**: Датасеты от экспертов автомобильной индустрии
- **Масштабируемость**: Тысячи размеченных изображений

### Метрики качества:
- **Точность классификации**: ожидается >90%
- **Recall для повреждений**: ожидается >85%
- **F1-score**: ожидается >88%

## 🔍 Устранение неполадок

### Проблема: API ключ не работает
**Решение**: 
1. Проверьте правильность ключа
2. Убедитесь что у вас есть доступ к датасетам
3. Проверьте лимиты вашего аккаунта

### Проблема: Ошибка загрузки
**Решение**:
1. Проверьте интернет соединение
2. Попробуйте ручную загрузку
3. Проверьте свободное место на диске

### Проблема: Неправильная классификация
**Решение**:
1. Проверьте маппинг классов в `create_data_config()`
2. Убедитесь что изображения в правильных папках
3. Перезапустите обучение модели

## 📞 Поддержка

Для получения помощи:
1. Проверьте документацию Roboflow: https://docs.roboflow.com
2. Изучите примеры в папке `examples/`
3. Проверьте логи в `data/logs/`

---

**Статус интеграции**: ✅ Готово к использованию  
**Последнее обновление**: 13.09.2025  
**Версия**: 1.0.0