#!/bin/bash
# Quick API test script

echo "🧪 Testing API endpoints..."
echo ""

BASE_URL="http://localhost:8000"

# Test health endpoint
echo "1. Testing health endpoint..."
curl -s "$BASE_URL/" | python -m json.tool
echo ""

# Test bigram (Module 3)
echo "2. Testing Module 3 (Bigram)..."
curl -s -X POST "$BASE_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"start_word": "The", "length": 15}' | python -m json.tool
echo ""

# Test GPT-2 (Module 9)
echo "3. Testing Module 9 (GPT-2)..."
curl -s -X POST "$BASE_URL/generate_with_gpt2" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?", "max_length": 50}' | python -m json.tool
echo ""

# Test RL model (Assignment 5)
echo "4. Testing Assignment 5 (RL Model)..."
curl -s -X POST "$BASE_URL/ask/rl" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is DNA?", "max_length": 80}' | python -m json.tool
echo ""

# Test model info
echo "5. Getting model info..."
curl -s "$BASE_URL/model/info" | python -m json.tool
echo ""

echo "✅ API testing complete!"
echo "📖 Full documentation: $BASE_URL/docs"
