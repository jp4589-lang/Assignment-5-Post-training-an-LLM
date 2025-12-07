"""
RL Post-Training Script for GPT-2
Uses Policy Gradient (REINFORCE) to train GPT-2 to respond in a specific format.
"""
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from datasets import load_dataset
from tqdm import tqdm
import json
import os
from pathlib import Path
from typing import Tuple
from rl_environment import ResponseFormatEnv, compute_shaped_reward


class GPT2RLTrainer:
    """
    RL Trainer for post-training GPT-2 with format enforcement.
    Uses REINFORCE (policy gradient) algorithm.
    """
    
    def __init__(
        self,
        base_model_path: str = "openai-community/gpt2",  # Default to vanilla GPT-2
        device: str = None
    ):
        # Auto-detect device
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        
        self.device = device
        print(f"Using device: {self.device}")
        
        # Check if Module 9 model exists, otherwise use base GPT-2
        module9_paths = [
            Path("../HW1/models/gpt2_qa/best_model"),  # Relative path
            Path("/Users/william/sps_genai/HW1/models/gpt2_qa/best_model"),  # Absolute (local dev)
        ]
        
        # Use Module 9 if available, otherwise provided base_model_path
        if base_model_path == "openai-community/gpt2":  # Using default
            for path in module9_paths:
                if path.exists():
                    base_model_path = str(path)
                    print(f"✓ Found Module 9 model at: {base_model_path}")
                    break
            else:
                print("⚠️  Module 9 model not found, using vanilla GPT-2")
                print("   For best results, train Module 9 first: cd HW1 && python train_gpt2.py")
        
        # Load model and tokenizer
        print(f"Loading base model: {base_model_path}")
        self.tokenizer = GPT2Tokenizer.from_pretrained(base_model_path)
        self.model = GPT2LMHeadModel.from_pretrained(base_model_path)
        
        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model.config.pad_token_id = self.tokenizer.eos_token_id
        
        self.model.to(self.device)
        self.model.train()
        
        # Create environment
        self.env = ResponseFormatEnv(self.tokenizer)
        
        # Optimizer
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-5)
        
        # Training stats
        self.reward_history = []
    
    def generate_response(
        self,
        prompt: str,
        max_length: int = 100,
        temperature: float = 0.8,
        do_sample: bool = True
    ) -> Tuple[str, torch.Tensor]:
        """
        Generate response and compute log probabilities.
        
        Returns:
            response: Generated text
            log_probs: Log probabilities for generated tokens
        """
        # Format prompt as question
        formatted_prompt = f"Q: {prompt}\nA:"
        
        # Tokenize
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # Generate with tracking
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=input_ids.shape[1] + max_length,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.5,
                no_repeat_ngram_size=3,
                return_dict_in_generate=True,
                output_scores=True
            )
        
        generated_ids = outputs.sequences[0][input_ids.shape[1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Compute log probabilities for policy gradient
        # We'll recompute in training mode for gradient computation
        logits_list = outputs.scores  # List of tensors, one per generated token
        log_probs = []
        
        for i, token_id in enumerate(generated_ids):
            if i < len(logits_list):
                logits = logits_list[i][0]  # [vocab_size]
                log_prob = F.log_softmax(logits, dim=-1)[token_id]
                log_probs.append(log_prob)
        
        if log_probs:
            avg_log_prob = torch.stack(log_probs).mean()
        else:
            avg_log_prob = torch.tensor(0.0)
        
        return response, avg_log_prob
    
    def train_episode(self, prompt: str) -> float:
        """
        Train on a single episode (one prompt-response pair).
        Uses generation then re-forward pass for efficiency.
        
        Returns:
            reward: Episode reward
        """
        # Reset environment
        self.env.reset(prompt)
        
        # Generate response (no gradients)
        self.model.eval()
        formatted_prompt = f"Q: {prompt}\nA:"
        
        inputs = self.tokenizer(
            formatted_prompt,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        # Generate without gradients (faster)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=inputs["input_ids"].shape[1] + 100,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.5,
                no_repeat_ngram_size=3,
            )
        
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        response = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        
        # Compute reward
        reward, info = compute_shaped_reward(response, self.env)
        
        # Only update if reward is worth it (skip very negative rewards)
        if reward > -10:
            # Now do forward pass with gradients to compute loss
            self.model.train()
            
            # Prepare full sequence (prompt + response)
            full_sequence = torch.cat([inputs["input_ids"], generated_ids.unsqueeze(0)], dim=1)
            attention_mask_full = torch.ones_like(full_sequence)
            
            # Forward pass with gradients
            model_outputs = self.model(
                input_ids=full_sequence,
                attention_mask=attention_mask_full,
                return_dict=True
            )
            
            # Get logits for generated tokens
            logits = model_outputs.logits[:, inputs["input_ids"].shape[1]-1:-1, :]
            
            # Compute log probabilities
            log_probs = F.log_softmax(logits, dim=-1)
            
            # Get log probabilities of actual tokens generated
            token_log_probs = []
            for i, token_id in enumerate(generated_ids):
                token_log_prob = log_probs[0, i, token_id]
                token_log_probs.append(token_log_prob)
            
            if token_log_probs:
                total_log_prob = torch.stack(token_log_probs).sum()
                # Policy gradient: maximize reward
                loss = -total_log_prob * reward
                
                # Backprop
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
        
        return reward
    
    def train(
        self,
        dataset_name: str = "rajpurkar/squad",
        num_episodes: int = 500,
        save_path: str = "models/rl_gpt2",
        log_interval: int = 10
    ):
        """
        Train the model using RL.
        
        Args:
            dataset_name: HuggingFace dataset name
            num_episodes: Number of training episodes
            save_path: Path to save trained model
            log_interval: Logging frequency
        """
        print(f"\nLoading dataset: {dataset_name}")
        dataset = load_dataset(dataset_name, split="train")
        
        print(f"\nStarting RL training for {num_episodes} episodes...")
        print("=" * 60)
        
        for episode in tqdm(range(num_episodes), desc="Training"):
            # Sample random question from dataset
            sample = dataset[episode % len(dataset)]
            question = sample["question"]
            
            # Train episode
            reward = self.train_episode(question)
            self.reward_history.append(reward)
            
            # Log progress
            if (episode + 1) % log_interval == 0:
                avg_reward = sum(self.reward_history[-log_interval:]) / log_interval
                print(f"\nEpisode {episode + 1}/{num_episodes}")
                print(f"Average Reward (last {log_interval}): {avg_reward:.2f}")
                print(f"Latest Reward: {reward:.2f}")
        
        # Save model
        print(f"\nSaving model to {save_path}...")
        try:
            # Ensure absolute path
            save_path_abs = os.path.abspath(save_path)
            Path(save_path_abs).mkdir(parents=True, exist_ok=True)
            
            # Save model and tokenizer
            self.model.save_pretrained(save_path_abs)
            self.tokenizer.save_pretrained(save_path_abs)
            
            # Save reward history
            with open(os.path.join(save_path_abs, "reward_history.json"), "w") as f:
                json.dump(self.reward_history, f)
            
            print("✓ Training complete!")
            print(f"✓ Model saved to {save_path_abs}")
            
            # Verify files were created
            saved_files = os.listdir(save_path_abs)
            print(f"✓ Saved files: {', '.join(saved_files)}")
        except Exception as e:
            print(f"❌ Error saving model: {e}")
            raise
        
        return self.reward_history


def main():
    """Main training script."""
    import argparse
    
    parser = argparse.ArgumentParser(description="RL Post-Training for GPT-2")
    parser.add_argument("--base_model", default="openai-community/gpt2", help="Base model path (default: auto-detect Module 9 or vanilla GPT-2)")
    parser.add_argument("--episodes", type=int, default=500, help="Number of training episodes")
    parser.add_argument("--output", default="models/rl_gpt2", help="Output directory")
    parser.add_argument("--log_interval", type=int, default=10, help="Logging interval")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = GPT2RLTrainer(base_model_path=args.base_model)
    
    # Train
    trainer.train(
        num_episodes=args.episodes,
        save_path=args.output,
        log_interval=args.log_interval
    )
    
    print("\n" + "=" * 60)
    print("Training Summary:")
    print(f"Total Episodes: {args.episodes}")
    print(f"Final Average Reward: {sum(trainer.reward_history[-50:]) / min(50, len(trainer.reward_history)):.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
