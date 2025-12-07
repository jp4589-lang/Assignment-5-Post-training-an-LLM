"""
Train LSTM model for text generation (Module 7)
Based on Module 6 Practical 2 RNN
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import re
import requests
from collections import Counter
from pathlib import Path

# Import the LSTM model
from app.lstm_model import LSTMModel


class TextDataset(Dataset):
    def __init__(self, data, seq_len=30):
        self.data = data
        self.seq_len = seq_len

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        return (
            torch.tensor(self.data[idx:idx + self.seq_len]),
            torch.tensor(self.data[idx + 1:idx + self.seq_len + 1])
        )


def prepare_data():
    """Load and preprocess The Count of Monte Cristo text."""
    print("Loading text from Project Gutenberg...")
    url = "https://www.gutenberg.org/cache/epub/1184/pg1184.txt"
    text = requests.get(url).text

    # Keep only the main body (first 5 chapters for faster training)
    start_idx = text.find("Chapter 1.")
    end_idx = text.rfind("Chapter 5.")
    text = text[start_idx:end_idx]

    # Pre-processing
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    text = text.lower()

    # Tokenization
    tokens = text.split()
    print(f"Total tokens: {len(tokens)}")

    # Vocabulary construction (top 9998 words + PAD and UNK)
    counter = Counter(tokens)
    vocab = {word: idx + 2 for idx, (word, _) in enumerate(counter.most_common(9998))}
    vocab["<PAD>"] = 0
    vocab["<UNK>"] = 1
    inv_vocab = {idx: word for word, idx in vocab.items()}

    print(f"Vocabulary size: {len(vocab)}")

    # Encode tokens
    encoded = [vocab.get(word, vocab["<UNK>"]) for word in tokens]

    return encoded, vocab, inv_vocab


def train_lstm(epochs=15, batch_size=64, seq_len=30, lr=0.001):
    """Train the LSTM model."""
    
    # Set device
    if torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    print(f"Using device: {device}")

    # Prepare data
    encoded, vocab, inv_vocab = prepare_data()

    # Create dataset and dataloader
    print("\nCreating dataset...")
    train_dataset = TextDataset(encoded, seq_len=seq_len)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    print(f"Dataset size: {len(train_dataset)} sequences")

    # Initialize model
    print("\nInitializing LSTM model...")
    vocab_size = len(vocab)
    model = LSTMModel(vocab_size=vocab_size, embedding_dim=100, hidden_dim=128)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # Training loop
    print(f"\nTraining for {epochs} epochs...")
    model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(device)
            targets = targets.to(device)

            # Forward pass
            outputs, _ = model(inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    # Save model and vocabulary
    save_dir = Path("models/lstm_rnn")
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving model to {save_dir}...")
    
    # Save model state
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab': vocab,
        'inv_vocab': inv_vocab,
        'vocab_size': vocab_size,
        'embedding_dim': 100,
        'hidden_dim': 128
    }, save_dir / "lstm_model.pt")

    print("✓ Training complete!")

    # Test generation
    print("\n" + "="*70)
    print("Testing text generation...")
    print("="*70)
    
    model.eval()
    seed = "the count of monte cristo"
    generated = generate_text(model, seed, vocab, inv_vocab, device, length=50)
    print(f"\nSeed: '{seed}'")
    print(f"Generated: {generated}\n")

    return model, vocab, inv_vocab


def generate_text(model, seed_text, vocab, inv_vocab, device, length=50, temperature=1.0):
    """Generate text from the trained model."""
    model.eval()
    words = seed_text.lower().split()
    input_ids = [vocab.get(w, vocab["<UNK>"]) for w in words]
    input_tensor = torch.tensor(input_ids).unsqueeze(0).to(device)
    hidden = None

    with torch.no_grad():
        for _ in range(length):
            output, hidden = model(input_tensor, hidden)
            logits = output[0, -1] / temperature
            probs = torch.nn.functional.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
            words.append(inv_vocab.get(next_id, "<UNK>"))

            # Extend input sequence with new token
            input_ids.append(next_id)
            input_tensor = torch.tensor(input_ids).unsqueeze(0).to(device)

    return " ".join(words)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train LSTM model for text generation")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--seq_len", type=int, default=30, help="Sequence length")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    
    args = parser.parse_args()
    
    train_lstm(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        lr=args.lr
    )
