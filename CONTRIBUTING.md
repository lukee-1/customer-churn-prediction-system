# Contributing to Customer Churn Prediction System

We welcome contributions to the Customer Churn Prediction System! This document provides guidelines for contributors.

## Getting Started

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- Git
- PostgreSQL client tools (optional)

### Setup Development Environment

1. **Fork the Repository**
   ```bash
   git clone https://github.com/your-username/churn-prediction-system.git
   cd churn-prediction-system
   ```

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   pip install -r requirements-dev.txt
   ```

3. **Setup Environment**
   ```bash
   cp .env.example .env
   # Edit .env with your development configuration
   ```

4. **Start Development Services**
   ```bash
   docker-compose -f docker-compose.dev.yml up -d
   ```

5. **Run Database Migrations**
   ```bash
   python -c "from database.db import create_tables; create_tables()"
   ```

## Development Workflow

### 1. Create Feature Branch
```bash
git checkout -b feature/your-feature-name
```

### 2. Make Changes
- Follow the existing code style
- Add tests for new functionality
- Update documentation as needed

### 3. Run Tests
```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app --cov=ml tests/

# Run specific test file
pytest tests/test_api.py
```

### 4. Code Quality Checks
```bash
# Format code
black app/ ml/ dashboard/ database/

# Lint code
flake8 app/ ml/ dashboard/ database/

# Type checking
mypy app/ ml/ dashboard/ database/
```

### 5. Commit Changes
```bash
git add .
git commit -m "feat: add new feature description"
```

### 6. Push and Create Pull Request
```bash
git push origin feature/your-feature-name
# Create pull request on GitHub
```

## Code Standards

### Python Code Style
- Use Black for code formatting
- Follow PEP 8 guidelines
- Use type hints where possible
- Write comprehensive docstrings

### Example Function
```python
def predict_churn(customer_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict customer churn probability.
    
    Args:
        customer_data: Dictionary containing customer features
        
    Returns:
        Dictionary containing prediction results
        
    Raises:
        ValueError: If input data is invalid
    """
    # Implementation here
    pass
```

### Documentation Standards
- All public functions must have docstrings
- Use Google-style docstrings
- Include type hints
- Document exceptions

## Testing Guidelines

### Test Structure
```python
# tests/test_api.py
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_predict_endpoint():
    """Test single prediction endpoint."""
    response = client.post("/api/v1/predictions/predict", json={
        "customer_data": {
            "age": 45,
            "tenure": 24,
            # ... other fields
        }
    })
    
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert "probability" in data
```

### Test Coverage
- Aim for >90% code coverage
- Test all API endpoints
- Test ML pipeline components
- Test error conditions

## Project Structure

```
churn_prediction_system/
├── app/                    # FastAPI application
│   ├── api/               # API endpoints
│   ├── core/              # Core utilities
│   ├── models/            # Pydantic models
│   ├── services/          # Business logic
│   └── schemas/           # API schemas
├── ml/                    # Machine learning components
│   ├── data_processing.py # Data preprocessing
│   ├── train.py           # Model training
│   ├── evaluate.py        # Model evaluation
│   └── inference.py       # Model inference
├── dashboard/             # Streamlit dashboard
├── database/              # Database models and config
├── tests/                 # Test suite
├── docs/                  # Documentation
└── scripts/               # Utility scripts
```

## Pull Request Guidelines

### PR Description Template
```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Unit tests pass
- [ ] Integration tests pass
- [ ] Manual testing completed

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] Tests added/updated
```

### Review Process
1. **Automated Checks**: CI/CD pipeline runs tests and quality checks
2. **Code Review**: At least one maintainer must review
3. **Testing**: Ensure all tests pass
4. **Documentation**: Update relevant documentation
5. **Merge**: Maintainer merges after approval

## Release Process

### Version Bumping
- Follow Semantic Versioning (MAJOR.MINOR.PATCH)
- Update version in `app/main.py`
- Update CHANGELOG.md
- Create Git tag

### Release Steps
```bash
# Update version
git tag -a v1.0.1 -m "Release version 1.0.1"
git push origin v1.0.1

# Build and deploy
docker-compose build
docker-compose push
```

## Development Tips

### Debugging
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG

# Run with hot reload
uvicorn app.main:app --reload --log-level debug
```

### Database Operations
```bash
# Connect to database
docker-compose exec postgres psql -U churn_user -d churn_prediction_db

# Reset database
docker-compose exec postgres psql -U churn_user -d churn_prediction_db -c "DROP SCHEMA public CASCADE; CREATE SCHEMA public;"
```

### ML Development
```bash
# Train model locally
python ml/train.py --data-path data/sample.csv --output-dir models/

# Test inference
python ml/inference.py --model-path models/best_model.joblib
```

## Community Guidelines

### Code of Conduct
- Be respectful and inclusive
- Welcome newcomers and help them learn
- Focus on constructive feedback
- Maintain professional communication

### Getting Help
- Check existing documentation
- Search existing issues
- Create detailed issue reports
- Join community discussions

## Security

### Reporting Vulnerabilities
- Do not open public issues
- Email security team at security@example.com
- Include detailed description and reproduction steps
- Wait for confirmation before disclosing

### Security Best Practices
- Never commit secrets
- Use environment variables for configuration
- Follow secure coding practices
- Keep dependencies updated

## Recognition

### Contributors
- All contributors are recognized in the README
- Top contributors get special recognition
- Contributions are tracked in commit history

### Recognition Program
- Monthly contributor spotlight
- Annual awards for significant contributions
- Swag for active contributors

---

Thank you for contributing to the Customer Churn Prediction System!
