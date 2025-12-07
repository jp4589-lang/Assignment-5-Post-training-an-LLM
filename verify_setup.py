"""
Verify HW5 setup and environment
Run this before training to ensure everything is configured correctly
"""
import sys
from pathlib import Path


def check_dependencies():
    """Check if all required packages are installed."""
    print("🔍 Checking dependencies...")
    
    required = [
        ('torch', 'PyTorch'),
        ('transformers', 'HuggingFace Transformers'),
        ('datasets', 'HuggingFace Datasets'),
        ('fastapi', 'FastAPI'),
        ('uvicorn', 'Uvicorn'),
        ('pydantic', 'Pydantic'),
        ('tqdm', 'tqdm')
    ]
    
    missing = []
    for module, name in required:
        try:
            __import__(module)
            print(f"   ✓ {name}")
        except ImportError:
            print(f"   ✗ {name} - MISSING")
            missing.append(name)
    
    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print("   Run: pip install -r requirements.txt")
        return False
    
    print("✓ All dependencies installed\n")
    return True


def check_device():
    """Check available compute device."""
    import torch
    
    print("🖥️  Checking compute device...")
    
    if torch.backends.mps.is_available():
        device = "mps"
        print(f"   ✓ Apple Silicon (MPS) available")
    elif torch.cuda.is_available():
        device = "cuda"
        print(f"   ✓ CUDA GPU available")
    else:
        device = "cpu"
        print(f"   ⚠️  CPU only (training will be slower)")
    
    print(f"   Device: {device}\n")
    return device


def check_file_structure():
    """Verify project structure."""
    print("📁 Checking file structure...")
    
    required_files = [
        'requirements.txt',
        'train_rl_gpt2.py',
        'rl_environment.py',
        'demo_comparison.py',
        'app/main.py',
        'Dockerfile',
        'docker-compose.yml',
        'README.md'
    ]
    
    missing = []
    for file in required_files:
        path = Path(file)
        if path.exists():
            print(f"   ✓ {file}")
        else:
            print(f"   ✗ {file} - MISSING")
            missing.append(file)
    
    if missing:
        print(f"\n❌ Missing files: {', '.join(missing)}")
        return False
    
    print("✓ All required files present\n")
    return True


def check_model_availability():
    """Check if models can be downloaded."""
    print("🤖 Checking model availability...")
    
    try:
        from transformers import GPT2Tokenizer
        print("   Testing HuggingFace connection...")
        tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
        print("   ✓ Can download models from HuggingFace")
        print(f"   ✓ Base model: openai-community/gpt2\n")
        return True
    except Exception as e:
        print(f"   ✗ Error: {e}")
        print("   ⚠️  Check internet connection\n")
        return False


def check_trained_model():
    """Check if RL-trained model exists."""
    print("📦 Checking for trained model...")
    
    model_path = Path("models/rl_gpt2")
    
    if model_path.exists():
        files = list(model_path.glob("*"))
        print(f"   ✓ Trained model found at {model_path}")
        print(f"   Files: {len(files)}")
        return True
    else:
        print(f"   ℹ️  No trained model found (run train_rl_gpt2.py)")
        return False


def test_import():
    """Test importing main modules."""
    print("\n🧪 Testing module imports...")
    
    try:
        print("   Importing rl_environment...")
        from rl_environment import ResponseFormatEnv, compute_shaped_reward
        print("   ✓ rl_environment")
        
        print("   Testing reward function...")
        from transformers import GPT2Tokenizer
        tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
        env = ResponseFormatEnv(tokenizer)
        env.reset("Test question")
        reward, info = compute_shaped_reward("That is a great question. Test answer. Let me know if you have any other questions!", env)
        print(f"   ✓ Reward function works (test reward: {reward:.1f})")
        
        return True
    except Exception as e:
        print(f"   ✗ Import error: {e}")
        return False


def main():
    """Run all verification checks."""
    print("=" * 60)
    print("HW5 SETUP VERIFICATION")
    print("=" * 60)
    print()
    
    checks = [
        ("Dependencies", check_dependencies),
        ("Device", lambda: check_device() is not None),
        ("File Structure", check_file_structure),
        ("Model Availability", check_model_availability),
        ("Module Imports", test_import),
        ("Trained Model", check_trained_model),
    ]
    
    results = {}
    for name, check_func in checks:
        try:
            results[name] = check_func()
        except Exception as e:
            print(f"❌ {name} check failed: {e}\n")
            results[name] = False
    
    print("=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status:10} {name}")
    
    all_critical_passed = all([
        results.get("Dependencies", False),
        results.get("File Structure", False),
        results.get("Module Imports", False)
    ])
    
    print("\n" + "=" * 60)
    
    if all_critical_passed:
        print("✅ SYSTEM READY")
        print("=" * 60)
        print("\nNext steps:")
        if not results.get("Trained Model", False):
            print("   1. Train model: python train_rl_gpt2.py --episodes 50")
            print("   2. Run demo: python demo_comparison.py")
            print("   3. Start API: uvicorn app.main:app --reload")
        else:
            print("   1. Run demo: python demo_comparison.py")
            print("   2. Start API: uvicorn app.main:app --reload")
            print("   3. Visit: http://localhost:8000/docs")
        print("\nOr use Docker:")
        print("   docker-compose up --build")
        return 0
    else:
        print("❌ SETUP INCOMPLETE")
        print("=" * 60)
        print("\nPlease fix the issues above before proceeding.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
