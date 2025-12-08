"""
FastAPI Application - Complete Text Generation API
Modules 3, 7, 9, and Assignment 5 (RL Post-Training)
"""
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
from pathlib import Path
from typing import Optional, List
from .bigram_model import BigramModel
from .lstm_model import LSTMModel


app = FastAPI(
    title="Complete Text Generation API",
    description="Modules 3-9 + RL Post-Training (Assignment 5)",
    version="2.0.0"
)


# ========================================
# Module 3 & 7: Bigram and LSTM Setup
# ========================================

# Sample corpus for bigram model
CORPUS = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

# Initialize bigram model
_bigram_model = None

def get_bigram_model():
    """Lazy load bigram model."""
    global _bigram_model
    if _bigram_model is None:
        _bigram_model = BigramModel(CORPUS)
    return _bigram_model


# LSTM model cache
_lstm_model = None
_lstm_vocab = None
_stoi = None
_itos = None

# Sample corpus for LSTM vocabulary (fallback if no trained model)
corpus = [
    "The Count of Monte Cristo is a novel written by Alexandre Dumas. "
    "It tells the story of Edmond Dantès, who is falsely imprisoned and later seeks revenge.",
    "this is another example sentence",
    "we are generating text based on bigram probabilities",
    "bigram models are simple but effective"
]

def load_lstm_model():
    """
    Load LSTM model. Tries to load trained model first, falls back to untrained.
    """
    global _lstm_model, _lstm_vocab, _stoi, _itos
    
    if _lstm_model is not None:
        return _lstm_model, _stoi, _itos
    
    # Try to load trained model
    model_path = Path("models/lstm_rnn/lstm_model.pt")
    
    if model_path.exists():
        print(f"Loading trained LSTM model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=get_device())
        
        _stoi = checkpoint['vocab']
        _itos = checkpoint['inv_vocab']
        vocab_size = checkpoint['vocab_size']
        
        _lstm_model = LSTMModel(
            vocab_size=vocab_size,
            embedding_dim=checkpoint.get('embedding_dim', 100),
            hidden_dim=checkpoint.get('hidden_dim', 128)
        )
        _lstm_model.load_state_dict(checkpoint['model_state_dict'])
        _lstm_model.to(get_device())
        _lstm_model.eval()
        print(f"✓ Trained LSTM model loaded (vocab size: {vocab_size})")
    else:
        print("No trained model found, using untrained LSTM with basic vocabulary...")
        # Build vocab from corpus (fallback)
        text = " ".join(corpus).lower().split()
        vocab = sorted(set(text))
        
        _stoi = {w: i for i, w in enumerate(vocab)}
        _itos = {i: w for w, i in _stoi.items()}
        vocab_size = len(vocab)
        
        # Initialize untrained LSTM model
        _lstm_model = LSTMModel(vocab_size=vocab_size)
        _lstm_model.to(get_device())
        _lstm_model.eval()
        print(f"✓ Untrained LSTM model initialized (vocab size: {vocab_size})")
    
    return _lstm_model, _stoi, _itos


# Global model cache
_base_model = None
_rl_model = None
_tokenizer = None
_device = None


def get_device():
    """Auto-detect best available device."""
    global _device
    if _device is None:
        if torch.backends.mps.is_available():
            _device = "mps"
        elif torch.cuda.is_available():
            _device = "cuda"
        else:
            _device = "cpu"
    return _device


def load_base_model():
    """Load base GPT-2 model."""
    global _base_model, _tokenizer
    
    if _base_model is None:
        print("Loading base GPT-2 model...")
        _tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
        _base_model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
        
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        
        _base_model.to(get_device())
        _base_model.eval()
        print(f"✓ Base model loaded on {get_device()}")
    
    return _base_model, _tokenizer


def load_rl_model():
    """Load RL post-trained GPT-2 model, fall back to base if not found."""
    global _rl_model, _tokenizer
    
    if _rl_model is None:
        rl_model_path = Path("models/rl_gpt2")
        
        if not rl_model_path.exists():
            print(f"⚠️  RL model not found at {rl_model_path}")
            print("   Falling back to base GPT-2. Train model using: python train_rl_gpt2.py")
            return load_base_model()  # Return base model as fallback
        
        print(f"Loading RL-trained model from {rl_model_path}...")
        _tokenizer = GPT2Tokenizer.from_pretrained(str(rl_model_path))
        _rl_model = GPT2LMHeadModel.from_pretrained(str(rl_model_path))
        
        if _tokenizer.pad_token is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        
        _rl_model.to(get_device())
        _rl_model.eval()
        print(f"✓ RL model loaded on {get_device()}")
    
    return _rl_model, _tokenizer


def generate_response(
    model,
    tokenizer,
    question: str,
    max_length: int = 100,
    temperature: float = 0.7
) -> str:
    """Generate response from model."""
    # Format as Q&A
    prompt = f"Q: {question}\nA:"
    
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True
    ).to(get_device())
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=inputs["input_ids"].shape[1] + max_length,
            temperature=temperature,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    
    return response.strip()


# ========================================
# Request/Response Models
# ========================================

class BigramRequest(BaseModel):
    start_word: str
    length: int = 20


class LSTMRequest(BaseModel):
    start_text: str
    length: int = 50


class QuestionRequest(BaseModel):
    question: str
    max_length: int = 100
    temperature: float = 0.7


class ComparisonRequest(BaseModel):
    question: str
    max_length: int = 100
    temperature: float = 0.7


# ========================================
# API Endpoints
# ========================================

@app.get("/")
def root():
    """Health check and endpoint directory."""
    return {
        "status": "online",
        "service": "Complete Text Generation API - Modules 3, 7, 9, Assignment 5",
        "device": get_device(),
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
        },
        "info_endpoint": "/model/info"
    }


# ========================================
# Module 3: Bigram Model Endpoints
# ========================================

@app.post("/generate")
def generate_bigram(request: BigramRequest):
    """
    Module 3: Generate text using bigram model.
    """
    try:
        model = get_bigram_model()
        text = model.generate_text(request.start_word, request.length)
        
        return {
            "generated_text": text,
            "model": "bigram",
            "module": "3",
            "start_word": request.start_word,
            "length": request.length
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/generate")
def generate_bigram_get(start_word: str = "The", length: int = 20):
    """
    Module 3: Generate text using bigram model (GET version).
    """
    model = get_bigram_model()
    text = model.generate_text(start_word, length)
    
    return {
        "generated_text": text,
        "model": "bigram",
        "module": "3"
    }


# ========================================
# Module 7: LSTM RNN Endpoints
# ========================================

@app.post("/generate_with_rnn")
def generate_with_rnn(request: LSTMRequest):
    """
    Module 7: Generate text using LSTM RNN.
    """
    lstm_model, stoi, itos = load_lstm_model()
    
    # Parse start word from start_text
    start_word = request.start_text.lower().strip().split()[0] if request.start_text else "the"
    
    if start_word not in stoi:
        return {
            "error": f"Start word '{start_word}' not in vocabulary.",
            "available_words": list(stoi.keys())[:20],
            "model": "lstm-rnn",
            "module": "7"
        }
    
    # Generate text using LSTM
    ids = [stoi[start_word]]
    hidden = None
    
    for _ in range(max(1, request.length)):
        x = torch.tensor([[ids[-1]]], dtype=torch.long).to(get_device())  # (1, 1)
        with torch.no_grad():
            output, hidden = lstm_model(x, hidden)  # output: (1, 1, vocab_size)
            logits = output[0, -1]  # Get last timestep: (vocab_size,)
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
        ids.append(next_id)
    
    words = [itos[i] for i in ids]
    generated_text = " ".join(words)
    
    return {
        "generated_text": generated_text,
        "model": "lstm-rnn",
        "module": "7",
        "start_word": start_word,
        "length": request.length
    }


# ========================================
# Module 9: GPT-2 Fine-tuned Endpoints
# ========================================

@app.post("/generate_with_gpt2")
def generate_with_gpt2(request: QuestionRequest):
    """
    Module 9: Generate text using fine-tuned GPT-2.
    Uses Module 9 fine-tuned model from HW1.
    """
    try:
        # Load Module 9 fine-tuned model (Docker mount, relative, or absolute)
        module9_paths = [
            Path("/app/hw1_models/gpt2_qa/best_model"),  # Docker volume mount
            Path("../HW1/models/gpt2_qa/best_model"),  # Relative from HW5
            Path("/Users/william/sps_genai/HW1/models/gpt2_qa/best_model"),  # Absolute (local dev)
        ]
        
        module9_path = None
        for path in module9_paths:
            if path.exists():
                module9_path = path
                break
        
        if module9_path is None:
            # Fall back to base GPT-2
            print("⚠️  Module 9 model not found, using base GPT-2")
            print("   Train model using: cd HW1 && python train_gpt2.py")
            model, tokenizer = load_base_model()
            model_name = "base-gpt2"
        else:
            tokenizer = GPT2Tokenizer.from_pretrained(str(module9_path))
            model = GPT2LMHeadModel.from_pretrained(str(module9_path))
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            model.to(get_device())
            model.eval()
            model_name = "module9-finetuned-gpt2"
        
        response = generate_response(
            model,
            tokenizer,
            request.question,
            request.max_length,
            request.temperature
        )
        
        return {
            "question": request.question,
            "generated_text": response,
            "model": model_name,
            "module": "9"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/answer_question")
def answer_question(request: QuestionRequest):
    """
    Module 9: Answer questions using fine-tuned GPT-2.
    """
    return generate_with_gpt2(request)


# ========================================
# Assignment 5: RL Post-Training Endpoints
# ========================================


@app.post("/ask/base")
def ask_base_model(request: QuestionRequest):
    """
    Get answer from base GPT-2 model (no RL training).
    """
    try:
        model, tokenizer = load_base_model()
        response = generate_response(
            model,
            tokenizer,
            request.question,
            request.max_length,
            request.temperature
        )
        
        return {
            "question": request.question,
            "answer": response,
            "model": "base-gpt2",
            "format_enforced": False
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask/rl")
def ask_rl_model(request: QuestionRequest):
    """
    Get answer from RL post-trained GPT-2 model (with format enforcement).
    """
    try:
        model, tokenizer = load_rl_model()
        response = generate_response(
            model,
            tokenizer,
            request.question,
            request.max_length,
            request.temperature
        )
        
        # Check format compliance
        has_prefix = response.startswith("That is a great question.")
        has_suffix = response.endswith("Let me know if you have any other questions!")
        
        return {
            "question": request.question,
            "answer": response,
            "model": "rl-trained-gpt2",
            "format_enforced": True,
            "format_compliance": {
                "prefix": has_prefix,
                "suffix": has_suffix,
                "full_compliance": has_prefix and has_suffix
            }
        }
    
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask/compare")
def compare_models(request: ComparisonRequest):
    """
    Compare responses from base and RL-trained models side-by-side.
    """
    try:
        # Get base model response
        base_model, base_tokenizer = load_base_model()
        base_response = generate_response(
            base_model,
            base_tokenizer,
            request.question,
            request.max_length,
            request.temperature
        )
        
        # Get RL model response
        rl_model, rl_tokenizer = load_rl_model()
        rl_response = generate_response(
            rl_model,
            rl_tokenizer,
            request.question,
            request.max_length,
            request.temperature
        )
        
        # Check RL model format compliance
        has_prefix = rl_response.startswith("That is a great question.")
        has_suffix = rl_response.endswith("Let me know if you have any other questions!")
        
        return {
            "question": request.question,
            "base_model": {
                "answer": base_response,
                "model": "base-gpt2"
            },
            "rl_model": {
                "answer": rl_response,
                "model": "rl-trained-gpt2",
                "format_compliance": {
                    "prefix": has_prefix,
                    "suffix": has_suffix,
                    "full_compliance": has_prefix and has_suffix
                }
            }
        }
    
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=404,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/model/info")
def model_info():
    """Get comprehensive information about all models."""
    rl_model_path = Path("models/rl_gpt2")
    module9_path = Path("/Users/william/sps_genai/HW1/models/gpt2_qa/best_model")
    
    return {
        "device": get_device(),
        "models": {
            "module_3_bigram": {
                "name": "Bigram Language Model",
                "loaded": _bigram_model is not None,
                "corpus_size": len(CORPUS),
                "description": "Statistical bigram model for text generation"
            },
            "module_7_lstm": {
                "name": "LSTM RNN",
                "loaded": _lstm_model is not None,
                "description": "LSTM recurrent neural network (requires training)"
            },
            "module_9_gpt2": {
                "name": "Fine-tuned GPT-2 (Module 9)",
                "available": module9_path.exists(),
                "path": str(module9_path) if module9_path.exists() else None,
                "description": "GPT-2 fine-tuned on Nectar Q&A dataset",
                "training": "Supervised learning on question-answer pairs"
            },
            "base_gpt2": {
                "name": "openai-community/gpt2",
                "loaded": _base_model is not None,
                "description": "Base GPT-2 model (pre-trained, no fine-tuning)"
            },
            "assignment_5_rl": {
                "name": "RL Post-Trained GPT-2",
                "loaded": _rl_model is not None,
                "available": rl_model_path.exists(),
                "path": str(rl_model_path),
                "description": "Module 9 model + RL post-training for format enforcement",
                "training": "REINFORCE algorithm on SQuAD dataset",
                "format": {
                    "prefix": "That is a great question.",
                    "suffix": "Let me know if you have any other questions!"
                },
                "episodes_trained": 200
            }
        }
    }


@app.get("/models")
def list_models():
    """Quick list of available models and their endpoints."""
    return {
        "available_models": [
            {"module": "3", "name": "Bigram", "endpoints": ["/generate"]},
            {"module": "7", "name": "LSTM", "endpoints": ["/generate_with_rnn"]},
            {"module": "9", "name": "GPT-2", "endpoints": ["/generate_with_gpt2", "/answer_question"]},
            {"assignment": "5", "name": "RL-GPT2", "endpoints": ["/ask/base", "/ask/rl", "/ask/compare"]}
        ],
        "info": "Use /model/info for detailed model information"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
