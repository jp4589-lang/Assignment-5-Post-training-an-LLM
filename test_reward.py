"""
Quick test script to verify RL environment and reward function
"""
from rl_environment import ResponseFormatEnv, compute_shaped_reward
from transformers import GPT2Tokenizer


def test_reward_function():
    """Test the reward function with different response formats."""
    tokenizer = GPT2Tokenizer.from_pretrained("openai-community/gpt2")
    env = ResponseFormatEnv(tokenizer)
    
    print("=" * 60)
    print("TESTING REWARD FUNCTION")
    print("=" * 60)
    
    test_cases = [
        {
            "name": "Perfect Format",
            "response": "That is a great question. Python is a programming language. Let me know if you have any other questions!"
        },
        {
            "name": "Missing Prefix",
            "response": "Python is a programming language. Let me know if you have any other questions!"
        },
        {
            "name": "Missing Suffix",
            "response": "That is a great question. Python is a programming language."
        },
        {
            "name": "Missing Both",
            "response": "Python is a programming language."
        },
        {
            "name": "Too Short",
            "response": "That is a great question. Yes. Let me know if you have any other questions!"
        }
    ]
    
    for test in test_cases:
        env.reset("Test question")
        reward, info = compute_shaped_reward(test["response"], env)
        
        print(f"\n📝 {test['name']}")
        print(f"   Response: {test['response'][:80]}...")
        print(f"   Reward: {reward:.1f}")
        print(f"   Info: {info}")
    
    print("\n" + "=" * 60)
    print("✓ Reward function test complete")
    print("=" * 60)


if __name__ == "__main__":
    test_reward_function()
