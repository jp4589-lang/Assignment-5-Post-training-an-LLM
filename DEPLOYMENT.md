# 🚀 Deployment Guide

## Quick Start Options

### Option 1: Local Development (Recommended for Testing)

```bash
# Start the API
./start_api.sh

# Or manually:
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Access at: http://localhost:8000

---

### Option 2: Docker (Recommended for Production)

#### Using Docker Compose (Easiest)

```bash
# Build and start
docker-compose up --build

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

#### Using Docker directly

```bash
# Build image
docker build -t rl-gpt2-api .

# Run container
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  rl-gpt2-api

# Run with GPU (if available)
docker run --gpus all -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  rl-gpt2-api
```

---

## Testing the API

### Automated Tests

```bash
# Make sure API is running first, then:
./test_api.sh
```

### Manual Testing

```bash
# Health check
curl http://localhost:8000/

# Module 3: Bigram
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"start_word": "The", "length": 20}'

# Module 9: GPT-2
curl -X POST http://localhost:8000/generate_with_gpt2 \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?", "max_length": 100}'

# Assignment 5: RL Model
curl -X POST http://localhost:8000/ask/rl \
  -H "Content-Type: application/json" \
  -d '{"question": "What is DNA?", "max_length": 100}'

# Compare models
curl -X POST http://localhost:8000/ask/compare \
  -H "Content-Type: application/json" \
  -d '{"question": "Explain quantum computing"}'
```

---

## Interactive Documentation

Once the API is running:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Environment Setup

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized deployment)
- 4GB+ RAM (for model loading)
- GPU recommended (MPS/CUDA) but not required

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import uvicorn, fastapi, transformers; print('✓ All packages installed')"
```

---

## Port Configuration

Default port: `8000`

To change:

```bash
# Local
uvicorn app.main:app --host 0.0.0.0 --port 8080

# Docker
docker run -p 8080:8000 rl-gpt2-api
```

---

## Troubleshooting

### Issue: Port already in use

```bash
# Find process using port 8000
lsof -ti:8000

# Kill process
kill -9 $(lsof -ti:8000)

# Or use different port
uvicorn app.main:app --port 8001
```

### Issue: Model not found

```bash
# Check if RL model exists
ls -la models/rl_gpt2/

# If missing, train first:
python train_rl_gpt2.py --episodes 200
```

### Issue: Memory error

- Reduce batch size in generation
- Use CPU instead of GPU: set `device="cpu"` in code
- Close other applications

### Issue: Docker build fails

```bash
# Clean Docker cache
docker system prune -a

# Rebuild without cache
docker-compose build --no-cache
```

---

## Production Deployment

### Using Docker Compose (Recommended)

1. Update `docker-compose.yml` for production:
   - Remove `--reload` flag
   - Add environment variables
   - Configure resource limits

2. Deploy:
```bash
docker-compose -f docker-compose.yml up -d
```

### Using Cloud Services

#### AWS (EC2 + Docker)
```bash
# Install Docker on EC2
sudo yum update -y
sudo yum install docker -y
sudo service docker start

# Clone repo and run
git clone <your-repo>
cd HW5
docker-compose up -d
```

#### Heroku
```bash
heroku create your-app-name
heroku container:push web
heroku container:release web
```

---

## Monitoring

### Health Checks

```bash
# Check API status
curl http://localhost:8000/

# Check all models
curl http://localhost:8000/model/info
```

### Logs

```bash
# Docker logs
docker-compose logs -f rl-gpt2-api

# Local logs
# Uvicorn outputs to stdout automatically
```

---

## Performance Tips

1. **GPU Usage**: API auto-detects MPS (Mac) or CUDA (Linux/Windows)
2. **Model Caching**: Models load once and stay in memory
3. **Concurrent Requests**: FastAPI handles multiple requests asynchronously
4. **Memory**: Keep models under 4GB RAM for smooth operation

---

## Security Notes

For production:

1. Add authentication (API keys, OAuth)
2. Enable HTTPS
3. Set rate limiting
4. Use environment variables for secrets
5. Run as non-root user in Docker

---

## Support

- **Documentation**: See `README.md` and `API_ENDPOINTS.md`
- **Issues**: Check GitHub Issues
- **Swagger UI**: http://localhost:8000/docs for interactive testing
