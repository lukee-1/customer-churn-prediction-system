#!/usr/bin/env python3
"""
Local development runner for Customer Churn Prediction System.
This script starts the API server and dashboard locally without Docker.
"""

import os
import sys
import subprocess
import threading
import time
import signal
from pathlib import Path

def print_banner():
    """Print startup banner."""
    print("=" * 80)
    print("🚀 Customer Churn Prediction System - Local Development")
    print("=" * 80)
    print("Starting services...")
    print()

def check_python_version():
    """Check Python version."""
    if sys.version_info < (3, 10):
        print("❌ Python 3.10+ is required")
        print(f"Current version: {sys.version}")
        sys.exit(1)
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'fastapi', 'uvicorn', 'streamlit', 'pandas', 
        'numpy', 'sklearn', 'sqlalchemy', 'pydantic'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            if package == 'sklearn':
                __import__('sklearn')
            else:
                __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
        sys.exit(1)
    
    print("✅ All dependencies installed")

def setup_environment():
    """Setup environment variables."""
    if not os.path.exists('.env'):
        print("📝 Creating .env file from template...")
        with open('.env.example', 'r') as f:
            template = f.read()
        
        with open('.env', 'w') as f:
            f.write(template)
        
        print("✅ .env file created")
        print("⚠️  Please edit .env file with your configuration")
    else:
        print("✅ .env file exists")

def create_directories():
    """Create necessary directories."""
    directories = ['logs', 'ml/models', 'ml/data']
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directories created")

def start_api_server():
    """Start FastAPI server."""
    print("🌐 Starting FastAPI server...")
    
    # Set environment variables
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path.cwd())
    env['DATABASE_URL'] = 'sqlite:///./churn_prediction.db'  # Use SQLite for local dev
    
    try:
        # Create database tables
        os.environ['DATABASE_URL'] = 'sqlite:///./churn_prediction.db'
        from database.db import create_tables
        create_tables()
        print("✅ Database tables created")
        
        # Start uvicorn server
        import uvicorn
        uvicorn.run(
            "app.main:app",
            host="0.0.0.0",
            port=8000,
            reload=False,  # Disable reload for stability
            log_level="info"
        )
    except Exception as e:
        print(f"❌ Failed to start API server: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

def start_dashboard():
    """Start Streamlit dashboard."""
    print("📊 Starting Streamlit dashboard...")
    
    # Wait a bit for API server to start
    time.sleep(3)
    
    try:
        # Set environment for dashboard
        env = os.environ.copy()
        env['API_BASE_URL'] = 'http://localhost:8000'
        
        # Start streamlit
        subprocess.run([
            'streamlit', 'run', 'dashboard/streamlit_app.py',
            '--server.address', '0.0.0.0',
            '--server.port', '8501',
            '--server.headless', 'true'
        ], env=env)
    except Exception as e:
        print(f"❌ Failed to start dashboard: {e}")

def create_sample_data():
    """Create sample data for testing."""
    print("📝 Creating sample data...")
    
    try:
        import pandas as pd
        import numpy as np
        
        # Generate sample data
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
        
        # Create target variable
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
        df.to_csv('ml/data/sample_customer_data.csv', index=False)
        
        print(f"✅ Sample data created with {n_samples} records")
        print(f"📊 Churn rate: {df['churn'].mean():.2%}")
        
    except Exception as e:
        print(f"❌ Failed to create sample data: {e}")

def signal_handler(signum, frame):
    """Handle shutdown signals."""
    print("\n🛑 Shutting down services...")
    sys.exit(0)

def main():
    """Main function."""
    print_banner()
    
    # Register signal handlers
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Setup checks
    check_python_version()
    check_dependencies()
    setup_environment()
    create_directories()
    create_sample_data()
    
    print()
    print("🚀 Starting services...")
    print()
    
    # Start dashboard in separate thread
    dashboard_thread = threading.Thread(target=start_dashboard, daemon=True)
    dashboard_thread.start()
    
    # Start API server in main thread
    try:
        start_api_server()
    except KeyboardInterrupt:
        print("\n🛑 Shutting down...")
        sys.exit(0)

if __name__ == "__main__":
    main()
