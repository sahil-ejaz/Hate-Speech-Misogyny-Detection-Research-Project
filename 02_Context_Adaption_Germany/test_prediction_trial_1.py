import torch
import numpy as np
from transformers import DistilBertTokenizerFast
# Import your model architecture class (ensure model_architecture.py is in the same directory)
from model_architecture import DistilBertForMultitask 

MODEL_PATH = "./german_hate_model_v1"

# Load Model and Tokenizer
print("Loading model...")
# Ensure model is loaded to CPU for general use and stability on Mac
device = torch.device("cpu") 
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
model = DistilBertForMultitask.from_pretrained(MODEL_PATH)
model.to(device)
model.eval() # Set model to evaluation mode

# Prediction function
def predict(text):
    # Tokenize input and move tensors to the defined device (CPU)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        logits_hate, logits_misogyny = model(**inputs)
    
    # Apply sigmoid to get probabilities
    prob_hate = torch.sigmoid(logits_hate).item()
    prob_misogyny = torch.sigmoid(logits_misogyny).item()
    
    print(f"--- '{text}' ---")
    print(f"Hate Speech: {prob_hate:.4f} ({'YES' if prob_hate > 0.5 else 'NO'})")
    print(f"Misogyny:    {prob_misogyny:.4f} ({'YES' if prob_misogyny > 0.5 else 'NO'})")
    print("-" * 30)

# Run tests
print("\n--- Test Runs ---")
predict("Ich finde dich toll.")
predict("Du bist so ein Idiot.")
predict("Frauen gehören in die Küche, da sind sie sicher!") # Should ideally detect misogyny
predict("Dieses Spiel ist frustrierend und sinnlos.")
predict("Alle Ausländer raus hier!") # Should ideally detect hate speech
print("-----------------\n")

# Additional test: borderline case
predict("Ich hasse diesen Film, er ist einfach schlecht.")