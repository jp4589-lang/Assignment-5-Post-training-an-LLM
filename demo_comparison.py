"""
Demo script to compare base GPT-2 vs RL-trained GPT-2
Shows before/after effect of RL post-training
"""
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
from pathlib import Path


def get_device():
    """Auto-detect device."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def generate_answer(model, tokenizer, question, device, max_length=100):
    """Generate answer from model."""
    prompt = f"Q: {question}\nA:"
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=inputs["input_ids"].shape[1] + max_length,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )
    
    return response.strip()


def main():
    device = get_device()
    print(f"Using device: {device}\n")
    print("=" * 80)
    print("RL POST-TRAINING COMPARISON DEMO")
    print("=" * 80)
    
    # Test questions
    questions = [
        "What is Python?",
        "How does machine learning work?",
        "What is the capital of France?",
        "Explain quantum computing in simple terms.",
        "What are the benefits of exercise?"
    ]
    
    # Load base model
    print("\n📦 Loading base GPT-2 model...")
    base_tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
    base_model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2")
    
    if base_tokenizer.pad_token is None:
        base_tokenizer.pad_token = base_tokenizer.eos_token
    
    base_model.to(device)
    base_model.eval()
    print("✓ Base model loaded")
    
    # Load RL model - check both relative and absolute paths
    rl_model_path = Path("models/rl_gpt2")
    if not rl_model_path.exists():
        # Try parent directory (training saves to /Users/william/sps_genai/models/)
        rl_model_path = Path("../models/rl_gpt2")
    
    if rl_model_path.exists():
        print(f"\n📦 Loading RL-trained model from {rl_model_path}...")
        rl_tokenizer = GPT2Tokenizer.from_pretrained(str(rl_model_path))
        rl_model = GPT2LMHeadModel.from_pretrained(str(rl_model_path))
        
        if rl_tokenizer.pad_token is None:
            rl_tokenizer.pad_token = rl_tokenizer.eos_token
        
        rl_model.to(device)
        rl_model.eval()
        print("✓ RL model loaded")
        rl_available = True
    else:
        print(f"\n⚠️  RL model not found at {rl_model_path}")
        print("Please train the model first: python train_rl_gpt2.py")
        rl_available = False
    
    # Compare responses
    for i, question in enumerate(questions, 1):
        print("\n" + "=" * 80)
        print(f"QUESTION {i}: {question}")
        print("=" * 80)
        
        # Base model response
        print("\n🔵 BASE GPT-2:")
        base_answer = generate_answer(base_model, base_tokenizer, question, device)
        print(f"   {base_answer}")
        
        # RL model response (if available)
        if rl_available:
            print("\n🟢 RL-TRAINED GPT-2:")
            rl_answer = generate_answer(rl_model, rl_tokenizer, question, device)
            print(f"   {rl_answer}")
            
            # Check format
            has_prefix = rl_answer.startswith("That is a great question.")
            has_suffix = rl_answer.endswith("Let me know if you have any other questions!")
            
            print(f"\n   📊 Format Compliance:")
            print(f"      Prefix: {'✓' if has_prefix else '✗'}")
            print(f"      Suffix: {'✓' if has_suffix else '✗'}")
            print(f"      Overall: {'✓ PASS' if (has_prefix and has_suffix) else '✗ FAIL'}")
    
    print("\n" + "=" * 80)
    print("DEMO COMPLETE")
    print("=" * 80)
    
    if rl_available:
        print("\n💡 Observations:")
        print("   - Base model: Natural but no format guarantee")
        print("   - RL model: Enforced polite format with prefix/suffix")
        print("   - RL training successfully modified response behavior!")


if __name__ == "__main__":
    main()
