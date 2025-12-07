# HW5 Quick Start Guide

## 🚀 For Professors (Easiest Path)

### Option 1: Docker (Recommended - No Setup Required)

```bash
cd HW5
docker-compose up --build
```

Open browser: http://localhost:8000/docs

That's it! 🎉

### Option 2: Test Pre-Trained Model

If a trained model is already in `models/rl_gpt2`:

```bash
pip install -r requirements.txt
python demo_comparison.py
```

---

## 🎓 For Students (Full Workflow)

### Step 1: Install Dependencies

```bash
cd HW5
pip install -r requirements.txt
```

### Step 2: Test Reward Function (Optional)

```bash
python test_reward.py
```

### Step 3: Train RL Model

**Quick test** (50 episodes, ~5 minutes):
```bash
python train_rl_gpt2.py --episodes 50
```

**Full training** (500 episodes, ~30 minutes):
```bash
python train_rl_gpt2.py --episodes 500
```

### Step 4: Run Comparison Demo

```bash
python demo_comparison.py
```

### Step 5: Start API Server

```bash
uvicorn app.main:app --reload --port 8000
```

Open: http://localhost:8000/docs

---

## 📡 API Usage Examples

### Base Model (No RL)
```bash
curl -X POST http://localhost:8000/ask/base \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Python?",
    "max_length": 100,
    "temperature": 0.7
  }'
```

### RL-Trained Model (Format Enforced)
```bash
curl -X POST http://localhost:8000/ask/rl \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Python?",
    "max_length": 100,
    "temperature": 0.7
  }'
```

### Side-by-Side Comparison
```bash
curl -X POST http://localhost:8000/ask/compare \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is Python?"
  }'
```

---

## 🐛 Troubleshooting

### "RL model not found"
Train the model first:
```bash
python train_rl_gpt2.py --episodes 50
```

### Port 8000 already in use
```bash
# Kill existing process
lsof -ti:8000 | xargs kill -9

# Or use different port
uvicorn app.main:app --port 8001
```

### Out of memory during training
```bash
# Reduce batch size (edit train_rl_gpt2.py)
# Or use fewer episodes
python train_rl_gpt2.py --episodes 100
```

### Docker issues
```bash
# Clean rebuild
docker-compose down
docker-compose up --build --force-recreate
```

---

## ✅ Success Criteria

After training, the RL model should:
- ✅ Start responses with "That is a great question."
- ✅ End responses with "Let me know if you have any other questions!"
- ✅ Maintain coherent answer quality
- ✅ Show format compliance in `/model/info` endpoint

---

## 📊 Expected Results

### Before RL (Base GPT-2):
```
Q: What is machine learning?
A: Machine learning is a subset of AI that enables computers to learn from data.
```

### After RL (RL-Trained GPT-2):
```
Q: What is machine learning?
A: That is a great question. Machine learning is a subset of AI that enables computers to learn from data and improve their performance. Let me know if you have any other questions!
```

---

## 🎯 Key Files

- `train_rl_gpt2.py` - Main training script
- `rl_environment.py` - RL environment and rewards
- `app/main.py` - FastAPI application
- `demo_comparison.py` - Before/after demo
- `test_reward.py` - Reward function test

---

## 💡 Tips

1. **Start small**: Train with 50 episodes first to verify everything works
2. **GPU/MPS**: Automatically detected and used if available
3. **Monitoring**: Watch reward values increase during training
4. **Swagger UI**: Use http://localhost:8000/docs for interactive testing
5. **Docker**: Best for clean deployment and sharing

---

## 📞 Need Help?

Check the full README.md for detailed explanations of:
- RL components (states, actions, rewards)
- Training algorithm details
- Reward function customization
- Advanced configuration options
