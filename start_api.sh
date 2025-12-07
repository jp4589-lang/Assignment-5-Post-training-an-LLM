#!/bin/bash
# Start the FastAPI application with uvicorn

cd "$(dirname "$0")"

echo "🚀 Starting Complete Text Generation API..."
echo "📍 Modules 3, 7, 9 + Assignment 5 (RL Post-Training)"
echo ""
echo "Endpoints will be available at:"
echo "  http://localhost:8000"
echo "  http://localhost:8000/docs (Swagger UI)"
echo ""

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
