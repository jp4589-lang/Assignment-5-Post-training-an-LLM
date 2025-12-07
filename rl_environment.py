"""
RL Environment for Post-Training GPT-2
Enforces response format: "That is a great question. [answer] Let me know if you have any other questions!"
"""
import torch
from typing import Tuple, Dict, Any


class ResponseFormatEnv:
    """
    RL Environment for training GPT-2 to respond in a specific format.
    
    State: The prompt/question
    Action: Generated response
    Reward: Based on format compliance and quality
    """
    
    def __init__(self, tokenizer, max_length: int = 100):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.current_prompt = None
        self.required_prefix = "That is a great question."
        self.required_suffix = "Let me know if you have any other questions!"
        
    def reset(self, prompt: str) -> str:
        """Reset environment with a new prompt."""
        self.current_prompt = prompt
        return prompt
    
    def step(self, response: str) -> Tuple[float, bool, Dict[str, Any]]:
        """
        Evaluate the response and return reward using curriculum learning approach.
        Following Module 11: give incremental positive rewards for progress.
        
        Returns:
            reward: Float reward value
            done: Always True (episodic task)
            info: Dict with diagnostic information
        """
        reward = 0.0
        info = {}
        response_stripped = response.strip()
        
        # Incremental prefix rewards (curriculum learning)
        # Step 1: Starts with "That"
        if response_stripped.startswith("That"):
            reward += 2.0
            info['prefix_step1'] = 'has_that'
            
            # Step 2: Has "question" in first 50 chars
            if "question" in response_stripped[:50].lower():
                reward += 3.0
                info['prefix_step2'] = 'has_question'
                
                # Step 3: Starts with "That is a great question"
                if response_stripped.startswith("That is a great question"):
                    reward += 5.0
                    info['prefix_step3'] = 'exact_match'
                    
                    # Step 4: Has the period
                    if response_stripped.startswith(self.required_prefix):
                        reward += 5.0
                        info['prefix'] = 'perfect'
                    else:
                        info['prefix'] = 'close'
                else:
                    info['prefix'] = 'partial'
            else:
                info['prefix'] = 'started_well'
        else:
            reward -= 2.0
            info['prefix'] = 'missing'
        
        # Incremental suffix rewards
        # Step 1: Has "questions" near the end
        if "questions" in response_stripped[-100:].lower():
            reward += 2.0
            info['suffix_step1'] = 'has_questions'
            
            # Step 2: Ends with "other questions!"
            if response_stripped.endswith("other questions!"):
                reward += 3.0
                info['suffix_step2'] = 'has_ending'
                
                # Step 3: Has "Let me know"
                if "let me know" in response_stripped[-100:].lower():
                    reward += 5.0
                    info['suffix_step3'] = 'has_let_me_know'
                    
                    # Step 4: Perfect suffix
                    if response_stripped.endswith(self.required_suffix):
                        reward += 5.0
                        info['suffix'] = 'perfect'
                    else:
                        info['suffix'] = 'close'
                else:
                    info['suffix'] = 'partial'
            else:
                info['suffix'] = 'started_well'
        else:
            reward -= 2.0
            info['suffix'] = 'missing'
        
        # Length check (has content between prefix and suffix)
        content_length = len(response_stripped)
        min_length = len(self.required_prefix) + len(self.required_suffix) + 20
        
        if content_length >= min_length:
            reward += 3.0
            info['length'] = 'adequate'
        else:
            reward -= 1.0
            info['length'] = 'too_short'
        
        # Not too verbose
        if content_length < 500:
            reward += 2.0
            info['verbosity'] = 'appropriate'
        
        # Penalize repetition (diversity reward)
        words = response_stripped.split()
        if len(words) > 5:
            unique_words = len(set(words))
            diversity_ratio = unique_words / len(words)
            if diversity_ratio > 0.7:  # Good diversity
                reward += 3.0
                info['diversity'] = 'good'
            elif diversity_ratio < 0.4:  # Too repetitive
                reward -= 5.0
                info['diversity'] = 'repetitive'
            else:
                info['diversity'] = 'acceptable'
        
        # Big bonus for perfect format (like Module 11's +50 for ending in 'm')
        has_perfect_prefix = response_stripped.startswith(self.required_prefix)
        has_perfect_suffix = response_stripped.endswith(self.required_suffix)
        
        if has_perfect_prefix and has_perfect_suffix and content_length >= min_length:
            reward += 30.0  # Big bonus for perfect compliance
            info['format'] = 'perfect'
        else:
            info['format'] = 'improving'
        
        done = True  # Each question-answer is one episode
        
        return reward, done, info


def compute_shaped_reward(response: str, env: ResponseFormatEnv) -> Tuple[float, Dict[str, Any]]:
    """
    Compute shaped reward for a generated response.
    
    Args:
        response: Generated text
        env: Environment instance
    
    Returns:
        reward: Computed reward value
        info: Diagnostic information
    """
    reward, done, info = env.step(response)
    return reward, info
