# HW5: RL Post-Training for GPT-2

**Reinforcement Learning-based Post-Training for Format-Enforced Question Answering**

This project demonstrates how to use Reinforcement Learning to post-train a GPT-2 model to respond in a specific format without requiring supervised fine-tuning examples.

## 🎯 Objective

Post-train GPT-2 to answer questions in this format:
```
That is a great question. [answer content] Let me know if you have any other questions!
```

## 🧠 How It Works

1. **Base Model**: Starts with `openai-community/gpt2`
2. **RL Environment**: Defines states (prompts), actions (responses), and rewards (format compliance)
3. **Reward Shaping**: 
   - ✅ +10 points for correct prefix
   - ✅ +10 points for correct suffix  
   - ✅ +15 bonus for perfect format
   - ❌ -5 points for missing format elements
4. **Training**: Uses REINFORCE (policy gradient) algorithm
5. **Dataset**: SQuAD dataset for diverse questions

## 🚀 Quick Start

### ⚠️ Important: Trained Models Not Included

Trained models (~960 MB total) are excluded from GitHub due to file size limits. Choose one of the options below:

### Option 1: Docker with Base Models (5 minutes - Quick Demo)

```bash
# Build and run immediately with fallback models
docker-compose up --build

# API available at http://localhost:8000
# Note: Uses base GPT-2 models (no trained models) - limited functionality
```

### Option 2: Core Models (45 minutes - Recommended for Evaluation) ⭐

**Focus: Module 9 → Assignment 5 RL pipeline (the main assignment)**

```bash
# Install dependencies
pip install -r requirements.txt

# Step 1: Train Module 9 GPT-2 supervised learning (~15 minutes)
cd ../HW1
python train_gpt2.py --epochs 3 --dataset nectar
cd ../HW5

# Step 2: Train Assignment 5 RL on top of Module 9 (~30 minutes)
python train_rl_gpt2.py --episodes 200

# Step 3: Run API with trained models
docker-compose up --build
# OR: uvicorn app.main:app --reload --port 8000

# Test the RL format enforcement:
curl -X POST http://localhost:8000/ask/compare \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

**This demonstrates:**
- ✅ Module 9: Supervised fine-tuning on Nectar (182K samples)
- ✅ Assignment 5: RL post-training for format enforcement
- ✅ Complete training pipeline: vanilla GPT-2 → Nectar → RL
- ✅ Format comparison: base model vs RL model

### Option 3: Full Setup with All Models (60 minutes - Complete Experience)

```bash
pip install -r requirements.txt

# Train all modules
python train_lstm.py --epochs 15                    # Module 7 (~5 min)
cd ../HW1 && python train_gpt2.py --epochs 3 && cd ../HW5  # Module 9 (~15 min)
python train_rl_gpt2.py --episodes 200              # Assignment 5 (~30 min)

# Run API
docker-compose up --build
```

### Option 4: Quick Test (10 minutes - Minimal Training)

```bash
# Reduced epochs for quick functionality test
cd ../HW1 && python train_gpt2.py --epochs 1 && cd ../HW5  # ~5 min
python train_rl_gpt2.py --episodes 50                      # ~5 min

uvicorn app.main:app --reload --port 8000
```

## 📡 API Endpoints

### Health Check
```bash
GET /
```

### Ask Base Model (No RL)
```bash
curl -X POST http://localhost:8000/ask/base \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

### Ask RL-Trained Model (Format Enforced)
```bash
curl -X POST http://localhost:8000/ask/rl \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

### Compare Both Models
```bash
curl -X POST http://localhost:8000/ask/compare \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

### Model Info
```bash
GET /model/info
```

## 📊 Example Output

### Base GPT-2 (Before RL):
```
Q: What is Python?
A: Python is a high-level programming language. It's widely used for web development...
```

### RL-Trained GPT-2 (After RL):
```
Q: What is Python?
A: That is a great question. Python is a high-level programming language widely used for web development, data science, and automation. Let me know if you have any other questions!
```

## 🏗️ Project Structure

```
HW5/
├── app/
│   └── main.py              # FastAPI application
├── models/                  # Trained models (created after training)
│   └── rl_gpt2/            # RL-trained model
├── rl_environment.py        # RL environment and reward function
├── train_rl_gpt2.py         # RL training script
├── demo_comparison.py       # Before/after comparison demo
├── requirements.txt         # Python dependencies
├── Dockerfile              # Docker container definition
├── docker-compose.yml      # Docker Compose configuration
└── README.md              # This file
```

## 🔬 RL Components

### State
- Current question/prompt

### Action
- Generated response text

### Reward Function
```python
+ 10 points: Correct prefix ("That is a great question.")
+ 10 points: Correct suffix ("Let me know if you have any other questions!")
+  5 points: Adequate content length
+  2 points: Appropriate verbosity
+ 15 points: Perfect format bonus
-  5 points: Missing prefix/suffix
-  3 points: Too short response
-  2 points: Too verbose
```

### Policy
- GPT-2 model parameters (trained via policy gradient)

### Training Algorithm
- REINFORCE (Monte Carlo Policy Gradient)
- Optimizer: Adam with lr=1e-5
- Episodes: 500 (default)

## 📈 Training Details

**Training Time**: ~20-40 minutes on CPU (500 episodes)

**GPU/MPS Support**: Automatically detects and uses available acceleration

**Dataset**: SQuAD (Stanford Question Answering Dataset)

**Hyperparameters**:
- Learning rate: 1e-5
- Temperature: 0.8
- Max length: 100 tokens
- Gradient clipping: 1.0

## 🧪 Running Tests

```bash
# Quick test with 50 episodes
python train_rl_gpt2.py --episodes 50 --output models/rl_gpt2_test

# Full training
python train_rl_gpt2.py --episodes 500

# Compare results
python demo_comparison.py
```

## 📦 Dependencies

Core libraries:
- `transformers` - HuggingFace Transformers
- `torch` - PyTorch
- `datasets` - HuggingFace Datasets
- `fastapi` - Web API framework
- `uvicorn` - ASGI server

See `requirements.txt` for complete list.

## 🐳 Docker Deployment

The Docker setup is fully self-contained:

```bash
# Build
docker build -t rl-gpt2-api .

# Run
docker run -p 8000:8000 -v $(pwd)/models:/app/models rl-gpt2-api

# Or use docker-compose
docker-compose up
```

## 🎓 Assignment Requirements

✅ **Post-train LLM using RL** - Uses REINFORCE algorithm  
✅ **Specific response format** - "That is a great question..." format  
✅ **SQuAD dataset** - Uses `rajpurkar/squad` from HuggingFace  
✅ **GitHub ready** - Complete with Dockerfile and README  
✅ **Easy to run** - Docker-compose for one-command deployment  

## 🔍 Key Differences from Module 9

| Aspect | Module 9 (Supervised) | HW5 (RL Post-Training) |
|--------|----------------------|------------------------|
| **Approach** | Supervised fine-tuning | Reinforcement learning |
| **Training Data** | Question-answer pairs | Just questions (answers generated) |
| **Learning Signal** | Ground truth labels | Reward function |
| **Format Control** | Hope for generalization | Explicitly rewarded |
| **Flexibility** | Requires labeled data | Works with unlabeled questions |

## 📝 Notes

- The RL model maintains general QA capability while enforcing format
- Training is sample-efficient (~500 episodes)
- Can be extended to other format requirements by changing reward function
- Supports CPU, CUDA, and Apple Silicon (MPS)

## 🤝 For Professors

**To evaluate this assignment, choose one of:**

### Quick Evaluation (5 minutes - Demo only)
```bash
git clone <repo>
cd HW5
docker-compose up --build
```
- ✅ API starts with base GPT-2 models (fallback mode)
- ✅ Tests API structure and endpoint functionality
- ⚠️ Does not demonstrate trained model performance

### ⭐ Recommended: Core Assignment Evaluation (45 minutes)

**Focus on Module 9 → Assignment 5 RL pipeline:**

```bash
git clone <repo>
cd HW5
pip install -r requirements.txt

# Step 1: Train Module 9 supervised learning (~15 min)
cd ../HW1
python train_gpt2.py --epochs 3 --dataset nectar
cd ../HW5

# Step 2: Train Assignment 5 RL on top of Module 9 (~30 min)
python train_rl_gpt2.py --episodes 200

# Step 3: Test the complete pipeline
docker-compose up --build
```

**Then compare:**
```bash
# See the difference: base model vs RL-trained
curl -X POST http://localhost:8000/ask/compare \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?"}'
```

**This demonstrates:**
- ✅ Module 9: Supervised fine-tuning (Nectar dataset, 182K samples)
- ✅ Assignment 5: RL post-training with REINFORCE algorithm
- ✅ Format enforcement: "That is a great question..." structure
- ✅ Complete training pipeline: vanilla GPT-2 → Nectar → RL → format compliance

### Full Evaluation (60 minutes - All modules)
```bash
# Train everything including LSTM
python train_lstm.py --epochs 15          # Module 7 (~5 min)
cd ../HW1 && python train_gpt2.py --epochs 3 && cd ../HW5  # Module 9 (~15 min)
python train_rl_gpt2.py --episodes 200    # Assignment 5 (~30 min)

docker-compose up --build
```

### Test Key Endpoints
- **Swagger UI:** `http://localhost:8000/docs`
- **Compare models:** `POST /ask/compare` - Shows base vs RL side-by-side
- **RL model:** `POST /ask/rl` - Format-enforced responses
- **Base model:** `POST /ask/base` - No format enforcement
- **Module 9:** `POST /generate_with_gpt2` - Supervised fine-tuned
- **Module 7:** `POST /generate_with_rnn` - LSTM text generation

**Note:** Model files (~960 MB) not included in repo due to GitHub limits.

## 📚 References

- Module 11: Reinforcement Learning and LLMs
- SQuAD Dataset: https://huggingface.co/datasets/rajpurkar/squad
- REINFORCE Algorithm: Williams (1992)
- Policy Gradient Methods: Sutton & Barto

---

**Author**: William  
**Course**: SPS GenAI  
**Assignment**: HW5 - RL Post-Training  
**Date**: December 2025
