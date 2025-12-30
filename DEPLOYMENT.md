# Production Deployment Guide

## Overview

This guide provides step-by-step instructions for deploying the Customer Churn Prediction System in a production environment.

## Prerequisites

### Infrastructure Requirements
- **CPU**: 4+ cores (8+ recommended)
- **Memory**: 16GB+ RAM (32GB+ recommended)
- **Storage**: 100GB+ SSD (500GB+ recommended)
- **Network**: 1Gbps+ connectivity
- **Load Balancer**: Nginx/HAProxy or cloud load balancer
- **SSL Certificate**: Valid SSL certificate for HTTPS

### Software Requirements
- Docker 20.10+
- Docker Compose 2.0+
- PostgreSQL 15+ (if not using container)
- Redis 7+ (for production caching)
- Monitoring stack (Prometheus, Grafana)

## Security Configuration

### 1. Environment Variables
```bash
# Production .env configuration
DATABASE_URL=postgresql://user:secure_password@db-host:5432/churn_db
SECRET_KEY=your-super-secure-256-bit-secret-key-here
ALGORITHM=HS256
DEBUG=False
LOG_LEVEL=INFO

# SSL Configuration
SSL_CERT_PATH=/etc/ssl/certs/churn-cert.pem
SSL_KEY_PATH=/etc/ssl/private/churn-key.pem

# Rate Limiting
RATE_LIMIT_PER_MINUTE=120
REDIS_URL=redis://redis-host:6379/0

# Monitoring
PROMETHEUS_ENABLED=true
JAEGER_ENABLED=true
```

### 2. SSL/TLS Setup
```bash
# Generate production SSL certificates
certbot --nginx -d your-domain.com

# Or use your organization's certificates
cp your-cert.pem nginx/ssl/cert.pem
cp your-key.pem nginx/ssl/key.pem
```

### 3. Firewall Configuration
```bash
# Open only necessary ports
ufw allow 80/tcp
ufw allow 443/tcp
ufw allow 22/tcp
ufw enable
```

## Deployment Steps

### 1. Prepare Production Environment
```bash
# Clone repository
git clone <repository-url>
cd churn_prediction_system

# Create production environment file
cp .env.example .env.production
# Edit .env.production with production values

# Create production directories
mkdir -p logs
mkdir -p ml/models
mkdir -p nginx/ssl
mkdir -p backups
```

### 2. Deploy with Docker Compose
```bash
# Deploy production stack
docker-compose --profile production up -d

# Scale API services
docker-compose --profile production up -d --scale api=3

# Verify deployment
docker-compose --profile production ps
```

### 3. Database Setup
```bash
# Create production database
docker-compose exec postgres psql -U churn_user -d churn_prediction_db -c "
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
"

# Run migrations
docker-compose exec api python -c "from database.db import create_tables; create_tables()"
```

### 4. Load Production Model
```bash
# Copy trained model to production
scp trained_model.joblib user@server:/app/ml/models/

# Update model path in environment
echo "MODEL_PATH=/app/ml/models/trained_model.joblib" >> .env.production

# Restart API service
docker-compose restart api
```

### 5. Configure Monitoring
```bash
# Deploy monitoring stack
docker-compose -f docker-compose.monitoring.yml up -d

# Configure Prometheus targets
# Edit prometheus.yml to include API endpoints

# Set up Grafana dashboards
# Import pre-configured dashboards
```

## High Availability Setup

### 1. Database Replication
```yaml
# docker-compose.production.yml
postgres-master:
  image: postgres:15-alpine
  environment:
    POSTGRES_REPLICATION_USER: replicator
    POSTGRES_REPLICATION_PASSWORD: secure_password

postgres-slave:
  image: postgres:15-alpine
  environment:
    PGUSER: replicator
    POSTGRES_MASTER_SERVICE: postgres-master
```

### 2. Load Balancer Configuration
```nginx
# nginx.conf - Production load balancer
upstream api_backend {
    least_conn;
    server api1:8000 max_fails=3 fail_timeout=30s;
    server api2:8000 max_fails=3 fail_timeout=30s;
    server api3:8000 max_fails=3 fail_timeout=30s;
}

server {
    listen 443 ssl http2;
    server_name your-domain.com;
    
    # SSL configuration
    ssl_certificate /etc/ssl/certs/churn-cert.pem;
    ssl_certificate_key /etc/ssl/private/churn-key.pem;
    
    # Security headers
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains" always;
    
    location /api/ {
        proxy_pass http://api_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

### 3. Auto-scaling Configuration
```yaml
# docker-compose.autoscale.yml
version: '3.8'
services:
  api:
    deploy:
      replicas: 3
      update_config:
        parallelism: 1
        delay: 10s
      restart_policy:
        condition: on-failure
        delay: 5s
        max_attempts: 3
      resources:
        limits:
          cpus: '1.0'
          memory: 1G
        reservations:
          cpus: '0.5'
          memory: 512M
```

## Backup and Recovery

### 1. Database Backup
```bash
# Automated backup script
#!/bin/bash
BACKUP_DIR="/backups"
DATE=$(date +%Y%m%d_%H%M%S)

# Create database backup
docker-compose exec postgres pg_dump -U churn_user churn_prediction_db > $BACKUP_DIR/db_backup_$DATE.sql

# Compress backup
gzip $BACKUP_DIR/db_backup_$DATE.sql

# Keep only last 30 days
find $BACKUP_DIR -name "db_backup_*.sql.gz" -mtime +30 -delete
```

### 2. Model Backup
```bash
# Backup model files
#!/bin/bash
BACKUP_DIR="/backups"
DATE=$(date +%Y%m%d_%H%M%S)

tar -czf $BACKUP_DIR/models_backup_$DATE.tar.gz ml/models/

# Sync to cloud storage
aws s3 sync $BACKUP_DIR/ s3://your-backup-bucket/churn-prediction/
```

### 3. Recovery Procedures
```bash
# Database recovery
docker-compose exec postgres psql -U churn_user -d churn_prediction_db < backup.sql

# Model recovery
tar -xzf models_backup.tar.gz
docker-compose restart api
```

## Monitoring and Alerting

### 1. Key Metrics
- **API Response Time**: P95 < 100ms
- **Error Rate**: < 1%
- **Prediction Latency**: < 50ms
- **Database Connections**: < 80% max
- **Memory Usage**: < 85%
- **CPU Usage**: < 75%

### 2. Alerting Rules
```yaml
# prometheus-alerts.yml
groups:
  - name: churn-prediction
    rules:
      - alert: HighErrorRate
        expr: rate(http_requests_total{status=~"5.."}[5m]) > 0.01
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "High error rate detected"
      
      - alert: HighLatency
        expr: histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[5m])) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High API latency detected"
      
      - alert: DatabaseDown
        expr: up{job="postgres"} == 0
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Database is down"
```

### 3. Health Checks
```bash
# Comprehensive health check
#!/bin/bash
API_HEALTH=$(curl -s http://localhost:8000/api/v1/predictions/health | jq -r .status)
DB_HEALTH=$(docker-compose exec postgres pg_isready -U churn_user)
REDIS_HEALTH=$(docker-compose exec redis redis-cli ping)

if [ "$API_HEALTH" != "healthy" ] || [ "$DB_HEALTH" != "accepting connections" ] || [ "$REDIS_HEALTH" != "PONG" ]; then
    echo "Health check failed"
    exit 1
fi
```

## Performance Optimization

### 1. Database Optimization
```sql
-- Create indexes for performance
CREATE INDEX CONCURRENTLY idx_prediction_requests_created_at ON prediction_requests(created_at);
CREATE INDEX CONCURRENTLY idx_prediction_results_request_id ON prediction_results(request_id);
CREATE INDEX CONCURRENTLY idx_users_email ON users(email);

-- Partition large tables
CREATE TABLE prediction_results_2024 PARTITION OF prediction_results
FOR VALUES FROM ('2024-01-01') TO ('2025-01-01');
```

### 2. Caching Strategy
```python
# Redis caching for model predictions
@cache.memoize(timeout=300)  # 5 minutes
def get_cached_prediction(input_hash):
    return model_inference.predict_single(input_data)
```

### 3. Connection Pooling
```python
# Database connection pool
from sqlalchemy.pool import QueuePool

engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=20,
    max_overflow=30,
    pool_pre_ping=True,
    pool_recycle=3600
)
```

## Security Hardening

### 1. Network Security
```bash
# Network segmentation
docker network create --driver bridge churn-frontend
docker network create --driver bridge churn-backend
docker network create --driver bridge churn-database

# Connect services to appropriate networks
docker-compose exec api network connect churn-backend
docker-compose exec api network connect churn-frontend
```

### 2. Container Security
```yaml
# Docker security options
services:
  api:
    security_opt:
      - no-new-privileges:true
    read_only: true
    tmpfs:
      - /tmp
    user: "1001:1001"
```

### 3. Secrets Management
```bash
# Use Docker secrets
echo "secure_password" | docker secret create db_password -

# Or use HashiCorp Vault
vault kv put secret/churn-prediction/database password=secure_password
```

## Maintenance

### 1. Regular Tasks
- **Daily**: Backup database, check logs
- **Weekly**: Update models, review performance
- **Monthly**: Security updates, capacity planning
- **Quarterly**: Disaster recovery testing

### 2. Model Retraining
```bash
# Automated retraining script
#!/bin/bash
python ml/train.py --data-path /app/ml/data/latest_data.csv --output-path /app/ml/models/

# Test new model
python ml/test_model.py --model-path /app/ml/models/new_model.joblib

# Deploy if better
python ml/deploy_model.py --model-path /app/ml/models/new_model.joblib
```

### 3. Log Rotation
```yaml
# docker-compose.logging.yml
logging:
  driver: "json-file"
  options:
    max-size: "10m"
    max-file: "3"
```

## Troubleshooting

### Common Issues
1. **High Memory Usage**: Check for memory leaks, increase container limits
2. **Database Slow**: Add indexes, optimize queries, increase connections
3. **API Timeouts**: Check model loading, optimize inference code
4. **SSL Issues**: Verify certificate chain, check configuration

### Debug Commands
```bash
# Check container logs
docker-compose logs -f api

# Monitor resource usage
docker stats

# Database performance
docker-compose exec postgres psql -U churn_user -d churn_prediction_db -c "
SELECT query, calls, total_time, mean_time 
FROM pg_stat_statements 
ORDER BY total_time DESC 
LIMIT 10;
"
```

## Compliance

### GDPR Considerations
- Data anonymization in logs
- Right to deletion implementation
- Data processing records
- Privacy by design

### SOC 2 Compliance
- Access controls
- Audit logging
- Incident response
- Vulnerability management

---

**Note**: This guide should be adapted to your specific infrastructure and security requirements. Always test in a staging environment before deploying to production.
