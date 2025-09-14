#!/usr/bin/env python3
"""
Скрипт установки и настройки проекта Jolyn Bolsyn
"""

import os
import sys
import subprocess
import platform
from pathlib import Path

def print_banner():
    """Вывод баннера проекта"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                        JOLYN BOLSYN                         ║
    ║              Система определения состояния автомобиля        ║
    ║                                                              ║
    ║  🚗 Автоматическое определение чистоты и целостности        ║
    ║  🤖 Машинное обучение на базе PyTorch                      ║
    ║  🌐 Современный веб-интерфейс                               ║
    ║  🐳 Docker контейнеризация                                  ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_python_version():
    """Проверка версии Python"""
    print("🐍 Проверка версии Python...")
    if sys.version_info < (3, 8):
        print("❌ Ошибка: Требуется Python 3.8 или выше")
        print(f"   Текущая версия: {sys.version}")
        sys.exit(1)
    print(f"✅ Python {sys.version.split()[0]} - OK")

def check_system_requirements():
    """Проверка системных требований"""
    print("\n🔧 Проверка системных требований...")
    
    # Проверка операционной системы
    os_name = platform.system()
    print(f"   Операционная система: {os_name}")
    
    # Проверка доступной памяти (приблизительно)
    try:
        import psutil
        memory = psutil.virtual_memory()
        memory_gb = memory.total / (1024**3)
        print(f"   Доступная память: {memory_gb:.1f} GB")
        if memory_gb < 4:
            print("⚠️  Предупреждение: Рекомендуется минимум 4GB RAM")
    except ImportError:
        print("   Память: Не удалось определить (установите psutil для проверки)")
    
    print("✅ Системные требования проверены")

def create_directories():
    """Создание необходимых директорий"""
    print("\n📁 Создание структуры директорий...")
    
    directories = [
        "models",
        "data",
        "data/synthetic",
        "logs",
        "web_app/static",
        "web_app/static/css",
        "web_app/static/js",
        "web_app/static/images",
        "tests/performance",
        "docs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"   ✅ {directory}")
    
    print("✅ Структура директорий создана")

def install_dependencies():
    """Установка зависимостей Python"""
    print("\n📦 Установка зависимостей Python...")
    
    try:
        # Обновление pip
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"], 
                      check=True, capture_output=True)
        print("   ✅ pip обновлен")
        
        # Установка зависимостей
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                      check=True)
        print("   ✅ Зависимости установлены")
        
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Ошибка установки зависимостей: {e}")
        print("   Попробуйте установить вручную: pip install -r requirements.txt")
        return False
    
    return True

def setup_environment():
    """Настройка переменных окружения"""
    print("\n🌍 Настройка переменных окружения...")
    
    env_content = """
# Jolyn Bolsyn Environment Configuration

# Пути
PYTHONPATH=.
MODEL_PATH=./models/best_model.pth
DATA_PATH=./data
LOGS_PATH=./logs

# Веб-приложение
HOST=0.0.0.0
PORT=8000
DEBUG=True

# ML модель
DEVICE=auto
BATCH_SIZE=16
MAX_IMAGE_SIZE=10485760

# Безопасность
SECRET_KEY=your-secret-key-here
ALLOWED_HOSTS=localhost,127.0.0.1
"""
    
    with open(".env", "w", encoding="utf-8") as f:
        f.write(env_content)
    
    print("   ✅ Файл .env создан")
    print("   ⚠️  Не забудьте настроить SECRET_KEY для продакшена")

def create_gitignore():
    """Создание .gitignore файла"""
    print("\n📝 Создание .gitignore...")
    
    gitignore_content = """
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual Environment
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# Logs
logs/
*.log

# Models
models/*.pth
models/*.pkl
models/*.h5

# Data
data/raw/
data/processed/
data/synthetic/
*.csv
*.json

# Environment
.env
.env.local
.env.production

# Docker
.dockerignore

# OS
.DS_Store
Thumbs.db

# Temporary files
*.tmp
*.temp

# Jupyter Notebooks
.ipynb_checkpoints/

# Coverage
.coverage
htmlcov/

# pytest
.pytest_cache/
"""
    
    with open(".gitignore", "w", encoding="utf-8") as f:
        f.write(gitignore_content)
    
    print("   ✅ .gitignore создан")

def test_installation():
    """Тестирование установки"""
    print("\n🧪 Тестирование установки...")
    
    try:
        # Тест импорта основных модулей
        import torch
        import fastapi
        import uvicorn
        print("   ✅ Основные модули импортированы")
        
        # Тест инициализации модели
        sys.path.append("ml_model")
        from car_condition_model import CarConditionPredictor
        predictor = CarConditionPredictor()
        print("   ✅ ML модель инициализирована")
        
        # Тест веб-приложения
        sys.path.append("web_app")
        from app import app
        print("   ✅ Веб-приложение загружено")
        
    except ImportError as e:
        print(f"   ❌ Ошибка импорта: {e}")
        return False
    except Exception as e:
        print(f"   ❌ Ошибка тестирования: {e}")
        return False
    
    return True

def create_run_scripts():
    """Создание скриптов запуска"""
    print("\n🚀 Создание скриптов запуска...")
    
    # Скрипт запуска для Windows
    windows_script = """
@echo off
echo Starting Jolyn Bolsyn Web Application...
cd /d "%~dp0"
python web_app/app.py
pause
"""
    
    with open("start_windows.bat", "w", encoding="utf-8") as f:
        f.write(windows_script)
    
    # Скрипт запуска для Unix/Linux/Mac
    unix_script = """
#!/bin/bash
echo "Starting Jolyn Bolsyn Web Application..."
cd "$(dirname "$0")"
python3 web_app/app.py
"""
    
    with open("start_unix.sh", "w", encoding="utf-8") as f:
        f.write(unix_script)
    
    # Делаем скрипт исполняемым на Unix системах
    if platform.system() != "Windows":
        os.chmod("start_unix.sh", 0o755)
    
    print("   ✅ Скрипты запуска созданы")
    print("   Windows: start_windows.bat")
    print("   Unix/Linux/Mac: ./start_unix.sh")

def print_next_steps():
    """Вывод следующих шагов"""
    print("\n" + "="*60)
    print("🎉 УСТАНОВКА ЗАВЕРШЕНА УСПЕШНО!")
    print("="*60)
    
    print("\n📋 Следующие шаги:")
    print("\n1. 🚀 Запуск приложения:")
    if platform.system() == "Windows":
        print("   start_windows.bat")
    else:
        print("   ./start_unix.sh")
    print("   или")
    print("   python web_app/app.py")
    
    print("\n2. 🌐 Откройте браузер:")
    print("   http://localhost:8000")
    
    print("\n3. 🤖 Обучение модели (опционально):")
    print("   cd ml_model")
    print("   python train_model.py")
    
    print("\n4. 🐳 Docker запуск:")
    print("   docker-compose up -d")
    
    print("\n5. 🧪 Запуск тестов:")
    print("   pytest tests/ -v")
    
    print("\n📚 Документация:")
    print("   README.md - Основная документация")
    print("   docs/ - Дополнительные материалы")
    
    print("\n🆘 Поддержка:")
    print("   GitHub Issues: https://github.com/your-repo/jolyn-bolsyn")
    print("   Email: support@jolyn-bolsyn.com")
    
    print("\n" + "="*60)

def main():
    """Основная функция установки"""
    print_banner()
    
    try:
        check_python_version()
        check_system_requirements()
        create_directories()
        
        if not install_dependencies():
            print("\n❌ Установка прервана из-за ошибок с зависимостями")
            sys.exit(1)
        
        setup_environment()
        create_gitignore()
        create_run_scripts()
        
        if test_installation():
            print("\n✅ Все тесты пройдены успешно")
        else:
            print("\n⚠️  Некоторые тесты не прошли, но установка завершена")
        
        print_next_steps()
        
    except KeyboardInterrupt:
        print("\n\n❌ Установка прервана пользователем")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Критическая ошибка: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()