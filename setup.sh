#!/bin/bash

# Customer Churn Prediction System - Setup Script
# This script sets up the complete development environment

set -e  # Exit on any error

echo "🚀 Setting up Customer Churn Prediction System..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_status "Docker and Docker Compose are installed"
}

# Check Python version
check_python() {
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version | cut -d' ' -f2)
        print_status "Python $PYTHON_VERSION is installed"
    else
        print_error "Python 3 is not installed. Please install Python 3.10+"
        exit 1
    fi
}

# Create environment file
setup_environment() {
    print_status "Setting up environment configuration..."
    
    if [ ! -f .env ]; then
        cp .env.example .env
        print_status "Created .env file from template"
        print_warning "Please edit .env file with your configuration before running the system"
    else
        print_status ".env file already exists"
    fi
}

# Create necessary directories
create_directories() {
    print_status "Creating necessary directories..."
    
    mkdir -p logs
    mkdir -p ml/models
    mkdir -p ml/data
    mkdir -p nginx/ssl
    
    print_status "Directories created"
}

# Generate SSL certificates for development
generate_ssl() {
    print_status "Generating SSL certificates for development..."
    
    if [ ! -f nginx/ssl/cert.pem ]; then
        openssl req -x509 -newkey rsa:4096 -keyout nginx/ssl/key.pem -out nginx/ssl/cert.pem -days 365 -nodes \
            -subj "/C=US/ST=State/L=City/O=Organization/CN=localhost"
        print_status "SSL certificates generated"
    else
        print_status "SSL certificates already exist"
    fi
}

# Build and start services
start_services() {
    print_status "Building and starting services..."
    
    # Build images
    docker-compose build
    
    # Start services
    docker-compose up -d
    
    print_status "Services started"
}

# Wait for services to be ready
wait_for_services() {
    print_status "Waiting for services to be ready..."
    
    # Wait for PostgreSQL
    echo "Waiting for PostgreSQL..."
    while ! docker-compose exec -T postgres pg_isready -U churn_user -d churn_prediction_db; do
        sleep 2
    done
    print_status "PostgreSQL is ready"
    
    # Wait for API
    echo "Waiting for API..."
    while ! curl -f http://localhost:8000/api/v1/predictions/health &> /dev/null; do
        sleep 5
    done
    print_status "API is ready"
    
    # Wait for Dashboard
    echo "Waiting for Dashboard..."
    while ! curl -f http://localhost:8501 &> /dev/null; do
        sleep 5
    done
    print_status "Dashboard is ready"
    
    # Wait for MLflow
    echo "Waiting for MLflow..."
    while ! curl -f http://localhost:5000 &> /dev/null; do
        sleep 5
    done
    print_status "MLflow is ready"
}

# Run database migrations
setup_database() {
    print_status "Setting up database..."
    
    # Create tables
    docker-compose exec -T api python -c "
from database.db import create_tables
create_tables()
print('Database tables created successfully')
"
    
    print_status "Database setup completed"
}

# Create sample data (optional)
create_sample_data() {
    print_status "Creating sample data..."
    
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
    
    print_status "Sample data created"
}

# Display access information
show_access_info() {
    print_status "System is ready! Access information:"
    echo ""
    echo "🌐 API Documentation: http://localhost:8000/docs"
    echo "📊 Dashboard: http://localhost:8501"
    echo "🔬 MLflow UI: http://localhost:5000"
    echo "🗄️ Database: localhost:5432"
    echo ""
    echo "🔑 Default Database Credentials:"
    echo "   Host: localhost"
    echo "   Port: 5432"
    echo "   Database: churn_prediction_db"
    echo "   Username: churn_user"
    echo "   Password: churn_secure_password_2024"
    echo ""
    echo "📝 Sample data available at: ml/data/sample_customer_data.csv"
    echo ""
    print_warning "Remember to update your .env file with production values!"
}

# Main execution
main() {
    print_status "Starting Customer Churn Prediction System setup..."
    
    check_docker
    check_python
    setup_environment
    create_directories
    generate_ssl
    
    print_status "Starting services..."
    start_services
    wait_for_services
    setup_database
    create_sample_data
    
    show_access_info
    
    print_status "Setup completed successfully! 🎉"
}

# Handle script interruption
trap 'print_error "Setup interrupted"; exit 1' INT

# Run main function
main
