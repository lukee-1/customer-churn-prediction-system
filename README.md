# Customer Churn Prediction System

A production-grade Customer Churn Prediction System built with Python, FastAPI, and Machine Learning. This system provides real-time churn predictions with comprehensive monitoring, security, and explainability features.

## 🚀 Features

### Core Functionality
- **Real-time Predictions**: Single and batch customer churn predictions
- **Probability Scoring**: Returns churn probability (0-1) with confidence scores
- **Model Explainability**: SHAP-based feature explanations for predictions
- **Multiple ML Models**: Logistic Regression, Random Forest, and XGBoost
- **Automated Model Selection**: Chooses best model based on ROC-AUC and precision-recall tradeoffs

### Production Features
- **Secure API**: Input validation, rate limiting, and security headers
- **Database Integration**: PostgreSQL for storing predictions and metadata
- **MLflow Tracking**: Experiment tracking and model registry
- **Comprehensive Logging**: Structured logging with security event tracking
- **Health Monitoring**: Health checks and system metrics
- **Docker Support**: Full containerization with Docker Compose

### User Interface
- **Streamlit Dashboard**: Interactive web interface for predictions and analytics
- **Batch Processing**: CSV upload for bulk predictions
- **Real-time Analytics**: Live monitoring and visualization
- **Model Performance**: Comprehensive evaluation metrics and visualizations

## 🏗️ Architecture

The system follows a layered architecture:

```
┌─────────────────┐
│   Presentation  │  (Streamlit Dashboard)
│     Layer       │
└─────────────────┘
        │
┌─────────────────┐
│   Application  │  (FastAPI Backend)
│     Layer       │
└─────────────────┘
        │
┌─────────────────┐
│      ML Layer   │  (Training, Evaluation, Inference)
└─────────────────┘
        │
┌─────────────────┐
│    Data Layer   │  (PostgreSQL Database)
└─────────────────┘
        │
┌─────────────────┐
│  Security Layer │  (Authentication, Validation, Logging)
└─────────────────┘
```

## 📋 Requirements

### System Requirements
- Python 3.10+
- Docker & Docker Compose
- 4GB+ RAM
- 10GB+ disk space

### Software Dependencies
- FastAPI (backend API)
- Streamlit (dashboard)
- PostgreSQL (database)
- SQLAlchemy (ORM)
- Pydantic (validation)
- Scikit-learn & XGBoost (ML)
- MLflow (experiment tracking)
- SHAP (explainability)

## 🛠️ Installation

### 1. Clone the Repository
```bash
git clone <repository-url>
cd churn_prediction_system
```

### 2. Environment Configuration
```bash
# Copy environment template
cp .env.example .env

# Edit environment variables
nano .env
```

### 3. Docker Deployment (Recommended)
```bash
# Start all services
docker-compose up -d

# Check service status
docker-compose ps

# View logs
docker-compose logs -f api
```

### 4. Local Development Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up PostgreSQL (local or cloud)
export DATABASE_URL="postgresql://user:password@localhost:5432/churn_db"

# Run database migrations
python -c "from database.db import create_tables; create_tables()"

# Start API server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# Start dashboard (separate terminal)
streamlit run dashboard/streamlit_app.py --server.port 8501
```

## 🚀 Quick Start

### 1. Access the Services
- **API Documentation**: http://localhost:8000/docs
- **Dashboard**: http://localhost:8501
- **MLflow UI**: http://localhost:5000

### 2. Train a Model
```python
# Sample training script
from ml.train import ModelTrainer
from ml.data_processing import DataProcessor
import pandas as pd

# Load your data
df = pd.read_csv('customer_data.csv')

# Initialize components
processor = DataProcessor()
trainer = ModelTrainer()

# Prepare data
X_train, X_test, y_train, y_test = processor.prepare_train_test_split(df)

# Train models
results = trainer.train_all_models(X_train, y_train, X_test, y_test)

# Save best model
model_path = trainer.save_best_model('./ml/models')
```

### 3. Make Predictions
```python
# Single prediction
from ml.inference import ModelInference

inference = ModelInference('./ml/models/best_model.joblib')

customer_data = {
    'age': 45,
    'tenure': 24,
    'monthly_charges': 89.99,
    'total_charges': 2159.76,
    # ... other features
}

result = inference.predict_single(customer_data)
print(f"Churn Probability: {result['probability']:.3f}")
```

### 4. API Usage
```bash
# Single prediction
curl -X POST "http://localhost:8000/api/v1/predictions/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customer_data": {
      "age": 45,
      "tenure": 24,
      "monthly_charges": 89.99,
      "total_charges": 2159.76,
      "gender": "Female",
      "contract": "Month-to-month"
    },
    "include_explanation": true
  }'

# Health check
curl "http://localhost:8000/api/v1/predictions/health"

# Model info
curl "http://localhost:8000/api/v1/predictions/model-info"
```

## 📊 API Endpoints

### Prediction Endpoints
- `POST /api/v1/predictions/predict` - Single prediction
- `POST /api/v1/predictions/predict-batch` - Batch prediction
- `GET /api/v1/predictions/model-info` - Model information
- `GET /api/v1/predictions/health` - Health check
- `GET /api/v1/predictions/stats` - Prediction statistics
- `POST /api/v1/predictions/simulate` - Simulation endpoint

### System Endpoints
- `GET /api/v1/health` - Global health check
- `GET /api/v1/metrics` - System metrics
- `GET /api/v1/info` - API information

## 🗄️ Database Schema

### Tables
- **users**: User authentication and authorization
- **prediction_requests**: Request tracking and metadata
- **prediction_results**: Prediction outcomes and probabilities
- **model_metadata**: Model versioning and performance metrics
- **system_logs**: Audit trail and security events

### Key Features
- Foreign key relationships for data integrity
- Timestamps for audit trails
- JSON fields for flexible metadata storage
- Indexing for performance optimization

## 🔒 Security Features

### Authentication & Authorization
- JWT-based authentication (configurable)
- Role-based access control
- API key management support

### Input Validation
- Pydantic schema validation
- SQL injection prevention
- XSS protection
- Input sanitization

### Rate Limiting
- Per-IP rate limiting
- Different limits for different endpoints
- Redis-based distributed limiting (production)

### Security Headers
- CORS configuration
- Security headers middleware
- SSL/TLS enforcement
- Content Security Policy

### Logging & Monitoring
- Structured security logging
- Suspicious request detection
- Audit trail for all predictions
- Error tracking and alerting

## 📈 Model Performance

### Evaluation Metrics
- **ROC-AUC**: Area under ROC curve
- **Precision-Recall AUC**: Area under PR curve
- **F1-Score**: Harmonic mean of precision and recall
- **Accuracy**: Overall prediction accuracy
- **Confusion Matrix**: Detailed classification results

### Model Comparison
- Cross-validation with stratified sampling
- Statistical significance testing
- Feature importance analysis
- Threshold optimization

### Explainability
- SHAP values for feature contributions
- Local and global explanations
- Feature impact visualization
- Decision boundary analysis

## 🔧 Configuration

### Environment Variables
```bash
# Database
DATABASE_URL=postgresql://user:password@localhost:5432/churn_db

# Security
SECRET_KEY=your-super-secret-key
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30

# ML Configuration
MLFLOW_TRACKING_URI=http://localhost:5000
MODEL_REGISTRY_PATH=./ml/models

# API Configuration
DEBUG=False
LOG_LEVEL=INFO
RATE_LIMIT_PER_MINUTE=60
```

### Model Configuration
- Model types: Logistic Regression, Random Forest, XGBoost
- Hyperparameter grids for each model
- Cross-validation configuration
- Feature engineering settings

## 📝 Monitoring & Logging

### Structured Logging
- JSON-formatted logs
- Request/response correlation
- Performance metrics
- Error tracking

### Health Checks
- Service availability
- Database connectivity
- Model loading status
- Resource utilization

### Metrics Collection
- Prediction volume and latency
- Model performance drift
- System resource usage
- Error rates and types

## 🚀 Deployment

### Docker Deployment
```bash
# Production deployment
docker-compose --profile production up -d

# Scale services
docker-compose up -d --scale api=3

# Update services
docker-compose pull && docker-compose up -d
```

### Kubernetes Deployment
```bash
# Apply Kubernetes manifests
kubectl apply -f k8s/

# Check deployment status
kubectl get pods -l app=churn-prediction

# View logs
kubectl logs -f deployment/churn-api
```

### Production Considerations
- Load balancing with Nginx
- SSL/TLS termination
- Database connection pooling
- Caching with Redis
- Monitoring with Prometheus/Grafana
- Log aggregation with ELK stack

## 🧪 Testing

### Unit Tests
```bash
# Run all tests
pytest tests/

# Run with coverage
pytest --cov=app tests/

# Run specific test file
pytest tests/test_api.py
```

### Integration Tests
```bash
# API integration tests
pytest tests/integration/test_api.py

# ML pipeline tests
pytest tests/integration/test_ml_pipeline.py
```

### Performance Tests
```bash
# Load testing
locust -f tests/performance/locustfile.py

# Stress testing
pytest tests/performance/test_load.py
```

## 📚 Documentation

### API Documentation
- Interactive Swagger UI at `/docs`
- OpenAPI specification at `/openapi.json`
- Request/response examples
- Error handling documentation

### Code Documentation
- Comprehensive docstrings
- Type hints throughout
- Architecture documentation
- Deployment guides

## 🤝 Contributing

### Development Workflow
1. Fork the repository
2. Create feature branch
3. Make changes with tests
4. Submit pull request
5. Code review and merge

### Code Standards
- Black code formatting
- Flake8 linting
- Type checking with mypy
- Pre-commit hooks

## 🐛 Troubleshooting

### Common Issues

#### Model Not Loading
```bash
# Check model file exists
ls -la ml/models/

# Verify model format
python -c "import joblib; print(joblib.load('ml/models/best_model.joblib'))"
```

#### Database Connection Issues
```bash
# Test database connection
python -c "from database.db import get_db; print('Database OK')"

# Check database status
docker-compose logs postgres
```

#### API Errors
```bash
# Check API logs
docker-compose logs api

# Test API health
curl http://localhost:8000/api/v1/predictions/health
```

### Performance Issues
- Monitor memory usage with `docker stats`
- Check database query performance
- Analyze API response times
- Review model inference latency

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

For support and questions:
- Create an issue in the repository
- Check the troubleshooting guide
- Review the API documentation
- Contact the development team

## 🔮 Future Enhancements

### Planned Features
- Real-time model retraining
- Advanced feature engineering
- Multi-tenant support
- Advanced analytics dashboard
- Mobile application

### Technical Improvements
- Microservices architecture
- Event-driven processing
- Advanced caching strategies
- Auto-scaling capabilities
- Enhanced security features

---

**Built with ❤️ for production-grade machine learning**
