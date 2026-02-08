import torch
from transformers import AutoTokenizer
from model_architecture import DistilBertForMultitask


MODEL_PATH = "./final_model"

def predict_text(text):
    print(f"\nAnalyzing: '{text}' ...")
    
    # Load Model and Tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-german-cased")
        model = DistilBertForMultitask.from_pretrained(MODEL_PATH)
    except OSError:
        print(f"ERROR: Model not found at '{MODEL_PATH}'. Please check the path.")
        return

    # Switching to evaluation mode
    model.eval()

    # Preparing text input for the model
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)

    # Performing prediction
    with torch.no_grad():
        logits_hate, logits_misogyny = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"])

    # Converting logits to probabilities using Sigmoid
    prob_hate = torch.sigmoid(logits_hate).item()
    prob_misogyny = torch.sigmoid(logits_misogyny).item()

    # Output results
    print(f"Hate Speech:       {prob_hate*100:.1f}%  -> {'YES' if prob_hate > 0.5 else 'NO'}")
    print(f"Misogyny:          {prob_misogyny*100:.1f}%  -> {'YES' if prob_misogyny > 0.5 else 'NO'}")
    print("-" * 30)

if __name__ == "__main__":
    # Test Sentences in German
    predict_text("Ich liebe diesen wunderschönen Tag!")
    predict_text("Du bist so ein Idiot, verschwinde von hier.")
    predict_text("Frauen gehören in die Küche und sollten den Mund halten.")