import sys
from classifier import classify
from config import CLASSIFIER_MODEL

def run(prompt: str):
    route, scores, reason = classify(prompt)

    print(f"\nRoute:   {route}")
    print(f"Reason:  {reason}")
    print(f"Scores:  {scores}")
    print(f"Classifier Model: {CLASSIFIER_MODEL}\n")

if __name__ == "__main__":
    prompt = " ".join(sys.argv[1:]) or "hello, what is a binary tree?"
    run(prompt)