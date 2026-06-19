from classifier import classify

# --- Test Prompts ---
# A list of tuples: (description, prompt_text)
test_prompts = [
    (
        "Simple, self-contained question",
        "What is the capital of France?"
    ),
    (
        "Slightly more complex explanation",
        "Explain the difference between a list and a tuple in Python."
    ),
    (
        "Request requiring precision and code",
        "Write a python function to calculate the factorial of a number using recursion. Include error handling for negative numbers."
    ),
    (
        "Vague request implying significant context is needed",
        "Why did my last build fail?"
    ),
    (
        "Open-ended architectural question",
        "What is the best way to design a scalable microservices architecture for a social media application? Compare REST vs. gRPC and discuss database choices."
    ),
    (
        "High-risk data modification task",
        "Write a SQL script to delete all users from the 'users' table who have not logged in for over a year and have no recent orders."
    )
]

def run_tests():
    """Runs the classifier against a set of test prompts."""
    print("--- Running Classifier Tests ---")
    for description, prompt in test_prompts:
        print(f"\n------------------------------------")
        print(f"Testing: {description}")
        print(f"Prompt:  '{prompt}'")
        print("------------------------------------")
        
        try:
            route, scores, reason = classify(prompt)
            print(f"  => Route:  {route}")
            print(f"  => Reason: {reason}")
            print(f"  => Scores: {scores}")
        except Exception as e:
            print(f"  => An error occurred: {e}")
            print("  => Please check your API keys in the .env file.")

if __name__ == "__main__":
    run_tests()
