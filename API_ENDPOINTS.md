# Complete API Endpoints

## Overview
This API combines all text generation work from Modules 3, 7, 9, and Assignment 5 (RL Post-Training).

## Base URL
```
http://localhost:8000
```

---

## Module 3: Bigram Model

### POST /generate
Generate text using bigram language model.

**Request:**
```json
{
  "start_word": "The",
  "length": 20
}
```

**Response:**
```json
{
  "generated_text": "The Count of Monte Cristo is a novel...",
  "model": "bigram",
  "module": "3",
  "start_word": "The",
  "length": 20
}
```

### GET /generate
Simple GET version for quick testing.

**Parameters:**
- `start_word` (default: "The")
- `length` (default: 20)

**Example:**
```bash
curl "http://localhost:8000/generate?start_word=The&length=15"
```

---

## Module 7: LSTM RNN

### POST /generate_with_rnn
Generate text using LSTM recurrent neural network.

**Request:**
```json
{
  "start_text": "Once upon a time",
  "length": 50
}
```

**Response:**
```json
{
  "generated_text": "Once upon a time [LSTM model not trained yet - placeholder response]",
  "model": "lstm-rnn",
  "module": "7",
  "note": "Train LSTM model first for actual text generation"
}
```

---

## Module 9: Fine-tuned GPT-2

### POST /generate_with_gpt2
Generate text using Module 9 fine-tuned GPT-2.

**Request:**
```json
{
  "question": "What is Python?",
  "max_length": 100,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "question": "What is Python?",
  "generated_text": "Python is a programming language...",
  "model": "module9-finetuned-gpt2",
  "module": "9"
}
```

### POST /answer_question
Alias for /generate_with_gpt2 - same functionality.

---

## Assignment 5: RL Post-Training

### POST /ask/base
Get answer from base GPT-2 (no RL training).

**Request:**
```json
{
  "question": "What is DNA?",
  "max_length": 100,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "question": "What is DNA?",
  "answer": "DNA is a molecule that contains...",
  "model": "base-gpt2",
  "format_enforced": false
}
```

### POST /ask/rl
Get answer from RL post-trained GPT-2 (with format enforcement).

**Request:**
```json
{
  "question": "What is DNA?",
  "max_length": 100,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "question": "What is DNA?",
  "answer": "That is a great question. DNA is genetic material. Let me know if you have any other questions!",
  "model": "rl-trained-gpt2",
  "format_enforced": true,
  "format_compliance": {
    "prefix": true,
    "suffix": true,
    "full_compliance": true
  }
}
```

### POST /ask/compare
Compare base and RL models side-by-side.

**Request:**
```json
{
  "question": "What is Python?",
  "max_length": 100,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "question": "What is Python?",
  "base_model": {
    "answer": "Python is a programming language...",
    "model": "base-gpt2"
  },
  "rl_model": {
    "answer": "That is a great question. Python is...",
    "model": "rl-trained-gpt2",
    "format_compliance": {
      "prefix": true,
      "suffix": true,
      "full_compliance": true
    }
  }
}
```

---

## Information Endpoints

### GET /
Health check and endpoint directory.

**Response:**
```json
{
  "status": "online",
  "service": "Complete Text Generation API - Modules 3, 7, 9, Assignment 5",
  "device": "mps",
  "modules": {
    "module_3": {
      "name": "Bigram Model",
      "endpoints": ["/generate"]
    },
    "module_7": {
      "name": "LSTM RNN",
      "endpoints": ["/generate_with_rnn"]
    },
    "module_9": {
      "name": "GPT-2 Fine-tuned",
      "endpoints": ["/generate_with_gpt2", "/answer_question"]
    },
    "assignment_5": {
      "name": "RL Post-Training",
      "endpoints": ["/ask/base", "/ask/rl", "/ask/compare"]
    }
  }
}
```

### GET /models
Quick list of available models.

### GET /model/info
Comprehensive information about all models including training details.

---

## Interactive Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Quick Start

```bash
# Start the API
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Or use Docker
docker-compose up
```

## Testing Examples

```bash
# Module 3: Bigram
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"start_word": "The", "length": 20}'

# Module 9: GPT-2
curl -X POST http://localhost:8000/generate_with_gpt2 \
  -H "Content-Type: application/json" \
  -d '{"question": "What is AI?", "max_length": 100}'

# Assignment 5: RL Model
curl -X POST http://localhost:8000/ask/rl \
  -H "Content-Type: application/json" \
  -d '{"question": "What is DNA?", "max_length": 100}'

# Compare models
curl -X POST http://localhost:8000/ask/compare \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```
