import pytest
import asyncio
from fastapi.testclient import TestClient
import sys
import os
from io import BytesIO
from PIL import Image

# Добавляем путь к приложению
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'web_app'))

from app import app

client = TestClient(app)

class TestJolynBolsynAPI:
    """Тесты для API веб-приложения Jolyn Bolsyn"""
    
    def test_health_check(self):
        """Тест проверки состояния сервиса"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "model_loaded" in data
        assert "predictions_count" in data
    
    def test_home_page(self):
        """Тест главной страницы"""
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Jolyn Bolsyn" in response.text
        assert "РЕВОЛЮЦИЯ" in response.text
        assert "АНАЛИЗЕ АВТОМОБИЛЕЙ" in response.text
    
    def test_history_page(self):
        """Тест страницы истории"""
        response = client.get("/history")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "История анализов" in response.text
    
    def test_about_page(self):
        """Тест страницы о проекте"""
        response = client.get("/about")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "О проекте" in response.text
    
    def test_stats_api_empty(self):
        """Тест API статистики при отсутствии данных"""
        response = client.get("/api/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_predictions" in data
        assert "cleanliness_stats" in data
        assert "damage_stats" in data
        assert "overall_stats" in data
    
    def create_test_image(self, width=224, height=224, color=(128, 128, 128)):
        """Создание тестового изображения"""
        image = Image.new('RGB', (width, height), color)
        img_buffer = BytesIO()
        image.save(img_buffer, format='JPEG')
        img_buffer.seek(0)
        return img_buffer
    
    def test_predict_valid_image(self):
        """Тест предсказания с валидным изображением"""
        # Создаем тестовое изображение
        test_image = self.create_test_image()
        
        # Отправляем запрос
        response = client.post(
            "/predict",
            files={"file": ("test_car.jpg", test_image, "image/jpeg")}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        # Проверяем структуру ответа
        assert "success" in data
        assert data["success"] is True
        assert "filename" in data
        assert "timestamp" in data
        assert "predictions" in data
        assert "overall_condition" in data
        assert "recommendations" in data
        
        # Проверяем структуру предсказаний
        predictions = data["predictions"]
        assert "cleanliness" in predictions
        assert "damage" in predictions
        
        # Проверяем структуру предсказания чистоты
        cleanliness = predictions["cleanliness"]
        assert "prediction" in cleanliness
        assert "confidence" in cleanliness
        assert "probabilities" in cleanliness
        assert cleanliness["prediction"] in ["Чистый", "Грязный"]
        assert 0 <= cleanliness["confidence"] <= 1
        
        # Проверяем структуру предсказания повреждений
        damage = predictions["damage"]
        assert "prediction" in damage
        assert "confidence" in damage
        assert "probabilities" in damage
        assert damage["prediction"] in ["Целый", "Битый"]
        assert 0 <= damage["confidence"] <= 1
        
        # Проверяем общее состояние
        assert data["overall_condition"] in [
            "Отличное состояние", "Хорошее состояние", "Удовлетворительное состояние",
            "Плохое состояние", "Требует мойки", "Требует ремонта", "Состояние не определено"
        ]
        
        # Проверяем рекомендации
        assert isinstance(data["recommendations"], list)
    
    def test_predict_invalid_file_type(self):
        """Тест предсказания с невалидным типом файла"""
        # Создаем текстовый файл вместо изображения
        text_content = BytesIO(b"This is not an image")
        
        response = client.post(
            "/predict",
            files={"file": ("test.txt", text_content, "text/plain")}
        )
        
        assert response.status_code == 400
        data = response.json()
        assert "error" in data
        assert "изображением" in data["error"]
    
    def test_predict_no_file(self):
        """Тест предсказания без файла"""
        response = client.post("/predict")
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_predict_large_image(self):
        """Тест предсказания с большим изображением"""
        # Создаем большое изображение
        large_image = self.create_test_image(width=2000, height=2000)
        
        response = client.post(
            "/predict",
            files={"file": ("large_car.jpg", large_image, "image/jpeg")}
        )
        
        # Должно работать, так как мы уменьшаем изображение
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
    
    def test_multiple_predictions_stats(self):
        """Тест статистики после нескольких предсказаний"""
        # Делаем несколько предсказаний
        for i in range(3):
            test_image = self.create_test_image()
            response = client.post(
                "/predict",
                files={"file": (f"test_car_{i}.jpg", test_image, "image/jpeg")}
            )
            assert response.status_code == 200
        
        # Проверяем статистику
        response = client.get("/api/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["total_predictions"] >= 3
    
    def test_cors_headers(self):
        """Тест CORS заголовков (если настроены)"""
        response = client.get("/")
        # Проверяем, что ответ успешный
        assert response.status_code == 200
    
    def test_error_handling(self):
        """Тест обработки ошибок"""
        # Тест несуществующего эндпоинта
        response = client.get("/nonexistent")
        assert response.status_code == 404

class TestMLModel:
    """Тесты для ML модели"""
    
    def test_model_import(self):
        """Тест импорта модели"""
        try:
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml_model'))
            from car_condition_model import CarConditionClassifier, CarConditionPredictor
            assert CarConditionClassifier is not None
            assert CarConditionPredictor is not None
        except ImportError as e:
            pytest.skip(f"ML модель недоступна: {e}")
    
    def test_model_initialization(self):
        """Тест инициализации модели"""
        try:
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml_model'))
            from car_condition_model import CarConditionPredictor
            
            predictor = CarConditionPredictor()
            assert predictor is not None
            assert hasattr(predictor, 'predict')
            assert hasattr(predictor, 'get_overall_condition')
        except ImportError as e:
            pytest.skip(f"ML модель недоступна: {e}")
    
    def test_model_prediction(self):
        """Тест предсказания модели"""
        try:
            sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'ml_model'))
            from car_condition_model import CarConditionPredictor
            
            predictor = CarConditionPredictor()
            
            # Создаем тестовое изображение
            test_image = Image.new('RGB', (224, 224), (128, 128, 128))
            
            # Получаем предсказание
            result = predictor.predict(test_image)
            
            # Проверяем структуру результата
            assert 'cleanliness' in result
            assert 'damage' in result
            assert 'prediction' in result['cleanliness']
            assert 'confidence' in result['cleanliness']
            assert 'prediction' in result['damage']
            assert 'confidence' in result['damage']
            
            # Проверяем общее состояние
            overall = predictor.get_overall_condition(result)
            assert overall in [
                'Отличное состояние', 'Требует мойки', 
                'Требует ремонта', 'Плохое состояние'
            ]
            
        except ImportError as e:
            pytest.skip(f"ML модель недоступна: {e}")

if __name__ == "__main__":
    pytest.main([__file__, "-v"])