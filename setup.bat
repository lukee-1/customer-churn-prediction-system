@echo off
REM Customer Churn Prediction System - Setup Script for Windows
REM This script sets up the complete development environment on Windows

echo 🚀 Setting up Customer Churn Prediction System...

REM Check if Docker is installed
docker --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker is not installed. Please install Docker Desktop first.
    pause
    exit /b 1
)

docker-compose --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Docker Compose is not installed. Please install Docker Compose first.
    pause
    exit /b 1
)

echo [INFO] Docker and Docker Compose are installed

REM Check Python version
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed. Please install Python 3.10+ first.
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version') do set PYTHON_VERSION=%%i
echo [INFO] Python %PYTHON_VERSION% is installed

REM Create environment file
if not exist .env (
    copy .env.example .env >nul
    echo [INFO] Created .env file from template
    echo [WARNING] Please edit .env file with your configuration before running the system
) else (
    echo [INFO] .env file already exists
)

REM Create necessary directories
echo [INFO] Creating necessary directories...
if not exist logs mkdir logs
if not exist ml\models mkdir ml\models
if not exist ml\data mkdir ml\data
if not exist nginx\ssl mkdir nginx\ssl

echo [INFO] Directories created

REM Generate SSL certificates for development
echo [INFO] Generating SSL certificates for development...
if not exist nginx\ssl\cert.pem (
    openssl req -x509 -newkey rsa:4096 -keyout nginx\ssl\key.pem -out nginx\ssl\cert.pem -days 365 -nodes -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost"
    echo [INFO] SSL certificates generated
) else (
    echo [INFO] SSL certificates already exist
)

REM Build and start services
echo [INFO] Building and starting services...
docker-compose build
docker-compose up -d

echo [INFO] Services started

REM Wait for services to be ready
echo [INFO] Waiting for services to be ready...

:wait_postgres
echo Waiting for PostgreSQL...
docker-compose exec -T postgres pg_isready -U churn_user -d churn_prediction_db >nul 2>&1
if %errorlevel% neq 0 (
    timeout /t 2 /nobreak >nul
    goto wait_postgres
)
echo [INFO] PostgreSQL is ready

:wait_api
echo Waiting for API...
curl -f http://localhost:8000/api/v1/predictions/health >nul 2>&1
if %errorlevel% neq 0 (
    timeout /t 5 /nobreak >nul
    goto wait_api
)
echo [INFO] API is ready

:wait_dashboard
echo Waiting for Dashboard...
curl -f http://localhost:8501 >nul 2>&1
if %errorlevel% neq 0 (
    timeout /t 5 /nobreak >nul
    goto wait_dashboard
)
echo [INFO] Dashboard is ready

:wait_mlflow
echo Waiting for MLflow...
curl -f http://localhost:5000 >nul 2>&1
if %errorlevel% neq 0 (
    timeout /t 5 /nobreak >nul
    goto wait_mlflow
)
echo [INFO] MLflow is ready

REM Setup database
echo [INFO] Setting up database...
docker-compose exec -T api python -c "from database.db import create_tables; create_tables(); print('Database tables created successfully')"
echo [INFO] Database setup completed

REM Create sample data
echo [INFO] Creating sample data...
docker-compose exec -T api python -c "
import pandas as pd
import numpy as np
from datetime import datetime
import json

# Generate sample customer data
np.random.seed(42)
n_samples = 1000

sample_data = {
    'age': np.random.randint(18, 80, n_samples),
    'tenure': np.random.randint(0, 72, n_samples),
    'monthly_charges': np.random.uniform(20, 200, n_samples),
    'total_charges': np.random.uniform(0, 10000, n_samples),
    'num_services': np.random.randint(1, 8, n_samples),
    'support_tickets': np.random.randint(0, 10, n_samples),
    'days_since_last_login': np.random.randint(1, 90, n_samples),
    'gender': np.random.choice(['Male', 'Female'], n_samples),
    'senior_citizen': np.random.choice(['Yes', 'No'], n_samples, p=[0.2, 0.8]),
    'partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.5, 0.5]),
    'dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
    'phone_service': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
    'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.4, 0.5, 0.1]),
    'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.3, 0.6, 0.1]),
    'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.4, 0.3]),
    'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.3, 0.3]),
    'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.4, 0.3]),
    'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.4, 0.3]),
    'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.3, 0.3]),
    'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.3, 0.3]),
    'contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.5, 0.3, 0.2]),
    'paperless_billing': np.random.choice(['Yes', 'No'], n_samples, p=[0.6, 0.4]),
    'payment_method': np.random.choice([
        'Electronic check', 'Mailed check', 
        'Bank transfer (automatic)', 'Credit card (automatic)'
    ], n_samples, p=[0.3, 0.2, 0.25, 0.25])
}

# Create target variable (churn) based on patterns
churn_prob = (
    (sample_data['tenure'] < 12) * 0.3 +
    (sample_data['contract'] == 'Month-to-month') * 0.2 +
    (sample_data['internet_service'] == 'Fiber optic') * 0.15 +
    (sample_data['payment_method'] == 'Electronic check') * 0.1 +
    np.random.normal(0, 0.1, n_samples)
)

sample_data['churn'] = (churn_prob > 0.15).astype(int)

# Save to CSV
df = pd.DataFrame(sample_data)
df.to_csv('/app/ml/data/sample_customer_data.csv', index=False)

print(f'Sample data created with {n_samples} records')
print(f'Churn rate: {df[\"churn\"].mean():.2%}')
"
echo [INFO] Sample data created

REM Display access information
echo.
echo [INFO] System is ready! Access information:
echo.
echo 🌐 API Documentation: http://localhost:8000/docs
echo 📊 Dashboard: http://localhost:8501
echo 🔬 MLflow UI: http://localhost:5000
echo 🗄️ Database: localhost:5432
echo.
echo 🔑 Default Database Credentials:
echo    Host: localhost
echo    Port: 5432
echo    Database: churn_prediction_db
echo    Username: churn_user
echo    Password: churn_secure_password_2024
echo.
echo 📝 Sample data available at: ml/data/sample_customer_data.csv
echo.
echo [WARNING] Remember to update your .env file with production values!
echo.
echo [INFO] Setup completed successfully! 🎉

pause
