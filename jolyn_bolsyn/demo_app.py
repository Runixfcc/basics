#!/usr/bin/env python3
"""
Демо-версия веб-приложения Jolyn Bolsyn
Упрощенная версия без ML зависимостей для быстрой демонстрации
"""

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
import os
import random
import base64
import io
from datetime import datetime
from PIL import Image

app = FastAPI(
    title="Jolyn Bolsyn - Демо версия",
    description="Демонстрация веб-интерфейса для определения состояния автомобиля",
    version="1.0.0-demo"
)

# Создание директорий если они не существуют
os.makedirs("web_app/static", exist_ok=True)
os.makedirs("web_app/templates", exist_ok=True)

# Настройка статических файлов и шаблонов
try:
    app.mount("/static", StaticFiles(directory="web_app/static"), name="static")
except:
    pass  # Игнорируем если директория не существует

templates = Jinja2Templates(directory="web_app/templates")

# История предсказаний для демо
prediction_history = []

# Мок-классы удалены - используются только реальные обученные модели

# Попытка загрузки реальной модели
predictor = None
try:
    from web_app.simple_model_predictor import SimpleModelPredictor
    predictor = SimpleModelPredictor()
    print("✅ Загружена реальная модель SimpleModelPredictor")
except Exception as e:
    print(f"❌ Ошибка загрузки реальной модели: {e}")
    raise RuntimeError("Демо-приложение не может работать без реальных моделей")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Главная страница"""
    html_content = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Jolyn Bolsyn - Демо</title>
    <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css" rel="stylesheet">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #0a0a0a 0%, #1a4a3a 50%, #0a0a0a 100%);
            color: #e0e0e0; min-height: 100vh; line-height: 1.6;
        }
        .container { max-width: 1200px; margin: 0 auto; padding: 0 20px; }
        .header {
            background: rgba(0, 0, 0, 0.8); backdrop-filter: blur(10px);
            border-bottom: 2px solid #2d5a4a; padding: 1rem 0;
        }
        .nav { display: flex; justify-content: space-between; align-items: center; }
        .logo { font-size: 1.8rem; font-weight: bold; color: #4ade80; text-decoration: none; }
        .main-content { padding: 3rem 0; }
        .hero { text-align: center; margin-bottom: 3rem; }
        .hero h1 {
            font-size: 3rem; margin-bottom: 1rem;
            background: linear-gradient(45deg, #4ade80, #22c55e);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
        .hero p { font-size: 1.2rem; color: #a0a0a0; max-width: 600px; margin: 0 auto; }
        .upload-section {
            background: rgba(0, 0, 0, 0.6); border: 2px dashed #2d5a4a;
            border-radius: 15px; padding: 3rem; text-align: center; margin-bottom: 2rem;
            transition: all 0.3s ease;
        }
        .upload-section:hover { border-color: #4ade80; background: rgba(0, 0, 0, 0.8); }
        .upload-icon { font-size: 4rem; color: #4ade80; margin-bottom: 1rem; }
        .file-input { display: none; }
        .upload-btn {
            background: linear-gradient(45deg, #22c55e, #16a34a); color: white;
            border: none; padding: 1rem 2rem; border-radius: 10px;
            font-size: 1.1rem; cursor: pointer; transition: all 0.3s ease; margin: 1rem;
        }
        .upload-btn:hover { transform: translateY(-2px); box-shadow: 0 10px 20px rgba(74, 222, 128, 0.3); }
        .preview-section, .results-section { display: none; background: rgba(0, 0, 0, 0.6); border-radius: 15px; padding: 2rem; margin-bottom: 2rem; }
        .preview-image { max-width: 100%; max-height: 400px; border-radius: 10px; margin-bottom: 1rem; }
        .result-card {
            background: rgba(45, 90, 74, 0.3); border-radius: 10px; padding: 1.5rem;
            margin-bottom: 1rem; border-left: 4px solid #4ade80;
        }
        .result-title { font-size: 1.3rem; color: #4ade80; margin-bottom: 0.5rem; }
        .result-value { font-size: 1.1rem; font-weight: bold; margin-bottom: 0.5rem; }
        .confidence { color: #a0a0a0; font-size: 0.9rem; }
        .overall-condition {
            background: linear-gradient(45deg, #22c55e, #16a34a); color: white;
            padding: 1rem; border-radius: 10px; text-align: center;
            font-size: 1.2rem; font-weight: bold; margin: 1rem 0;
        }
        .loading { display: none; text-align: center; padding: 2rem; }
        .spinner {
            border: 4px solid rgba(74, 222, 128, 0.3); border-top: 4px solid #4ade80;
            border-radius: 50%; width: 50px; height: 50px;
            animation: spin 1s linear infinite; margin: 0 auto 1rem;
        }
        @keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }
        .error {
            background: rgba(239, 68, 68, 0.2); border: 1px solid #ef4444;
            color: #fca5a5; padding: 1rem; border-radius: 10px; margin: 1rem 0; display: none;
        }
        .demo-badge {
            background: linear-gradient(45deg, #f59e0b, #d97706); color: white;
            padding: 0.5rem 1rem; border-radius: 20px; font-size: 0.9rem;
            position: absolute; top: 1rem; right: 1rem;
        }
    </style>
</head>
<body>
    <div class="demo-badge"><i class="fas fa-flask"></i> ДЕМО ВЕРСИЯ</div>
    
    <header class="header">
        <nav class="nav container">
            <a href="/" class="logo"><i class="fas fa-car"></i> Jolyn Bolsyn</a>
        </nav>
    </header>

    <main class="main-content container">
        <section class="hero">
            <h1>Определение состояния автомобиля</h1>
            <p>Демо-версия системы анализа состояния автомобиля по фотографии</p>
        </section>

        <section class="upload-section" id="uploadSection">
            <div class="upload-icon"><i class="fas fa-cloud-upload-alt"></i></div>
            <h2>Загрузите фотографию автомобиля</h2>
            <p>Перетащите изображение сюда или нажмите кнопку для выбора файла</p>
            <input type="file" id="fileInput" class="file-input" accept="image/*">
            <button class="upload-btn" onclick="document.getElementById('fileInput').click()">
                <i class="fas fa-upload"></i> Выбрать файл
            </button>
            <div style="color: #a0a0a0; margin-top: 1rem;">
                <p>Поддерживаемые форматы: JPG, PNG, GIF</p>
                <p><strong>Примечание:</strong> Это демо-версия с имитацией ML анализа</p>
            </div>
        </section>

        <section class="preview-section" id="previewSection">
            <h3>Предварительный просмотр</h3>
            <img id="previewImage" class="preview-image" alt="Предварительный просмотр">
            <button class="upload-btn" onclick="analyzeImage()">
                <i class="fas fa-search"></i> Анализировать изображение
            </button>
        </section>

        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Анализируем изображение...</p>
        </div>

        <div class="error" id="error"></div>

        <section class="results-section" id="resultsSection">
            <h2>Результаты анализа</h2>
            
            <div class="result-card">
                <div class="result-title"><i class="fas fa-sparkles"></i> Чистота</div>
                <div class="result-value" id="cleanlinessResult"></div>
                <div class="confidence" id="cleanlinessConfidence"></div>
            </div>

            <div class="result-card">
                <div class="result-title"><i class="fas fa-shield-alt"></i> Целостность</div>
                <div class="result-value" id="damageResult"></div>
                <div class="confidence" id="damageConfidence"></div>
            </div>

            <div class="overall-condition" id="overallCondition"></div>
        </section>
    </main>

    <script>
        let selectedFile = null;

        document.getElementById('fileInput').addEventListener('change', function(e) {
            const file = e.target.files[0];
            if (file) handleFileSelect(file);
        });

        const uploadSection = document.getElementById('uploadSection');
        uploadSection.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadSection.style.borderColor = '#4ade80';
        });
        uploadSection.addEventListener('dragleave', function(e) {
            e.preventDefault();
            uploadSection.style.borderColor = '#2d5a4a';
        });
        uploadSection.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadSection.style.borderColor = '#2d5a4a';
            const files = e.dataTransfer.files;
            if (files.length > 0) handleFileSelect(files[0]);
        });

        function handleFileSelect(file) {
            if (!file.type.startsWith('image/')) {
                showError('Пожалуйста, выберите изображение');
                return;
            }
            selectedFile = file;
            const reader = new FileReader();
            reader.onload = function(e) {
                document.getElementById('previewImage').src = e.target.result;
                document.getElementById('previewSection').style.display = 'block';
                hideError();
            };
            reader.readAsDataURL(file);
        }

        async function analyzeImage() {
            if (!selectedFile) {
                showError('Пожалуйста, выберите изображение');
                return;
            }

            document.getElementById('loading').style.display = 'block';
            document.getElementById('resultsSection').style.display = 'none';
            hideError();

            try {
                const formData = new FormData();
                formData.append('file', selectedFile);

                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });

                const result = await response.json();

                if (result.success) {
                    displayResults(result);
                } else {
                    showError(result.error || 'Ошибка при анализе изображения');
                }
            } catch (error) {
                showError('Ошибка соединения с сервером');
            } finally {
                document.getElementById('loading').style.display = 'none';
            }
        }

        function displayResults(result) {
            document.getElementById('cleanlinessResult').textContent = result.predictions.cleanliness.prediction;
            document.getElementById('cleanlinessConfidence').textContent = 
                `Уверенность: ${(result.predictions.cleanliness.confidence * 100).toFixed(1)}%`;
            document.getElementById('damageResult').textContent = result.predictions.damage.prediction;
            document.getElementById('damageConfidence').textContent = 
                `Уверенность: ${(result.predictions.damage.confidence * 100).toFixed(1)}%`;
            document.getElementById('overallCondition').textContent = result.overall_condition;
            document.getElementById('resultsSection').style.display = 'block';
        }

        function showError(message) {
            const errorDiv = document.getElementById('error');
            errorDiv.textContent = message;
            errorDiv.style.display = 'block';
        }

        function hideError() {
            document.getElementById('error').style.display = 'none';
        }
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)

@app.post("/predict")
async def predict_car_condition(file: UploadFile = File(...)):
    """API для предсказания состояния автомобиля (демо версия)"""
    try:
        # Проверка типа файла
        if not file.content_type.startswith('image/'):
            return JSONResponse(
                status_code=400,
                content={"error": "Загруженный файл должен быть изображением"}
            )
        
        # Чтение изображения
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Конвертация в RGB если необходимо
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Получение предсказания (демо)
        prediction_result = predictor.predict(image)
        
        # Получение общей оценки
        overall_condition = predictor.get_overall_condition(prediction_result)
        
        # Формирование результата
        result = {
            "success": True,
            "filename": file.filename,
            "timestamp": datetime.now().isoformat(),
            "predictions": prediction_result,
            "overall_condition": overall_condition,
            "demo_mode": True,
            "note": "Это демо-версия с имитацией ML анализа"
        }
        
        # Добавление в историю
        prediction_history.insert(0, result)
        if len(prediction_history) > 10:  # Ограничиваем историю
            prediction_history.pop()
        
        return JSONResponse(content=result)
        
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Ошибка обработки изображения: {str(e)}"}
        )

@app.get("/health")
async def health_check():
    """Проверка состояния сервиса"""
    return JSONResponse(content={
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "mode": "demo",
        "predictions_count": len(prediction_history)
    })

@app.get("/api/stats")
async def get_statistics():
    """API для получения статистики предсказаний"""
    if not prediction_history:
        return JSONResponse(content={
            "total_predictions": 0,
            "cleanliness_stats": {},
            "damage_stats": {},
            "overall_stats": {}
        })
    
    # Подсчет статистики
    total = len(prediction_history)
    cleanliness_stats = {}
    damage_stats = {}
    overall_stats = {}
    
    for pred in prediction_history:
        clean_pred = pred['predictions']['cleanliness']['prediction']
        cleanliness_stats[clean_pred] = cleanliness_stats.get(clean_pred, 0) + 1
        
        damage_pred = pred['predictions']['damage']['prediction']
        damage_stats[damage_pred] = damage_stats.get(damage_pred, 0) + 1
        
        overall_pred = pred['overall_condition']
        overall_stats[overall_pred] = overall_stats.get(overall_pred, 0) + 1
    
    return JSONResponse(content={
        "total_predictions": total,
        "cleanliness_stats": cleanliness_stats,
        "damage_stats": damage_stats,
        "overall_stats": overall_stats
    })

if __name__ == "__main__":
    print("🚗 Запуск демо-версии Jolyn Bolsyn...")
    print("📍 Доступно по адресу: http://localhost:8000")
    print("⚠️  Это демо-версия с имитацией ML анализа")
    
    uvicorn.run(
        "demo_app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )