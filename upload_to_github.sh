#!/bin/bash
# Upload HW5 to GitHub Assignment-5 Repository

set -e  # Exit on error

echo "🚀 Uploading HW5 to GitHub..."
echo ""

cd /Users/william/sps_genai/HW5

# Check if already a git repo
if [ -d ".git" ]; then
    echo "⚠️  Git repository already exists. Removing..."
    rm -rf .git
fi

# Initialize new repo
echo "📦 Initializing git repository..."
git init

# Add remote
echo "🔗 Adding GitHub remote..."
git remote add origin https://github.com/jp4589-lang/Assignment-5-Post-training-an-LLM.git

# Stage files
echo "📝 Staging files..."
git add .

# Show what will be committed
echo ""
echo "=== Files to be committed ==="
git status --short

echo ""
read -p "🤔 Does this look correct? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ Aborted."
    exit 1
fi

# Commit
echo "💾 Committing files..."
git commit -m "Initial commit: RL post-training for GPT-2

Features:
- RL post-training with REINFORCE algorithm on SQuAD
- Module 9 supervised fine-tuning on Nectar dataset
- Complete FastAPI with 14 endpoints (Modules 3, 7, 9, Assignment 5)
- Docker deployment with graceful fallback support
- Training scripts: train_lstm.py, train_rl_gpt2.py
- Comprehensive documentation with evaluation options
- Training pipeline: vanilla GPT-2 → Nectar → RL format enforcement

Trained models (~960 MB) excluded from repo (see .gitignore).
Professor can train models using provided scripts."

# Push
echo "🚀 Pushing to GitHub..."
git branch -M main
git push -u origin main

echo ""
echo "✅ Upload complete!"
echo "🌐 Repository: https://github.com/jp4589-lang/Assignment-5-Post-training-an-LLM"
echo ""
echo "📋 Next steps:"
echo "1. Visit the repository URL above"
echo "2. Verify all files are there (except models/)"
echo "3. Check README.md displays correctly"
echo "4. Test: git clone <repo> and docker-compose up"
