import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Fix for warnings

import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizerFast, Trainer, TrainingArguments
from torch.utils.data import Dataset
from sklearn.metrics import f1_score, accuracy_score
# Making sure this file is in the same folder or the class is defined
from model_architecture import DistilBertForMultitask 

# SETUP
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

MODEL_NAME = "distilbert-base-german-cased"
OUTPUT_DIR = "./german_hate_model_trial_2"
NUM_EPOCHS = 6
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
MAX_LENGTH = 128

# DATASET
class MultitaskDataset(Dataset):
    def __init__(self, encodings, labels_hate, labels_misogyny):
        self.encodings = encodings
        self.labels_hate = labels_hate
        self.labels_misogyny = labels_misogyny

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        # Labels as Float for loss calculation (BCEWithLogitsLoss needs Float)
        item['labels_hate'] = torch.tensor(self.labels_hate[idx], dtype=torch.float)
        item['labels_misogyny'] = torch.tensor(self.labels_misogyny[idx], dtype=torch.float)
        return item

    def __len__(self):
        return len(self.labels_hate)

# TRAINER
class MultitaskTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Extract labels from inputs
        labels_hate = inputs.pop("labels_hate")
        labels_misogyny = inputs.pop("labels_misogyny")
        
        # Forward Pass
        outputs = model(**inputs)
        # We expect the model to return a tuple of logits
        logits_hate, logits_misogyny = outputs
        
        # Calculate loss
        loss_fct = torch.nn.BCEWithLogitsLoss()
        
        # Flatten view(-1) ensures the shapes match
        loss_hate = loss_fct(logits_hate.view(-1), labels_hate.view(-1))
        
        # Calculate misogyny only where label is not -1
        mask = labels_misogyny != -1.0
        if mask.sum() > 0:
            loss_misogyny = loss_fct(logits_misogyny[mask].view(-1), labels_misogyny[mask].view(-1))
        else:
            loss_misogyny = torch.tensor(0.0, device=model.device)
            
        total_loss = loss_hate + loss_misogyny
        return (total_loss, outputs) if return_outputs else total_loss

    # Override for correct evaluation in multitask
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        has_labels = all(inputs.get(k) is not None for k in self.label_names)
        inputs = self._prepare_inputs(inputs)
        loss = None  # Default

        with torch.no_grad():
            labels_hate = inputs.pop("labels_hate") if has_labels else None
            labels_misogyny = inputs.pop("labels_misogyny") if has_labels else None

            outputs = model(**inputs)
            logits_hate, logits_misogyny = outputs

            if has_labels and not prediction_loss_only:
                # Calculate loss (like in compute_loss) for eval_loss
                loss_fct = torch.nn.BCEWithLogitsLoss()
                loss_hate = loss_fct(logits_hate.view(-1), labels_hate.view(-1))
                
                mask = labels_misogyny != -1.0
                if mask.sum() > 0:
                    loss_misogyny = loss_fct(logits_misogyny[mask].view(-1), labels_misogyny[mask].view(-1))
                else:
                    loss_misogyny = torch.tensor(0.0, device=model.device)
                
                loss = loss_hate + loss_misogyny

        if has_labels:
            labels = (labels_hate, labels_misogyny)
        else:
            labels = None

        return (loss, (logits_hate, logits_misogyny), labels)

# METRICS (CORRECTED)
def compute_metrics(eval_pred):
    # eval_pred.predictions contains the logits
    # eval_pred.label_ids contains the labels
    predictions = eval_pred.predictions
    label_ids = eval_pred.label_ids

    # --- FIX: Distinction Tuple vs Array ---
    if isinstance(predictions, tuple):
        logits_hate = predictions[0]
        logits_misogyny = predictions[1]
    else:
        # If it's an array [Batch, 2] -> use slicing!
        logits_hate = predictions[:, 0]
        logits_misogyny = predictions[:, 1]
        
    # Unpack labels (TrainingArguments label_names often results in tuple)
    if isinstance(label_ids, tuple):
        labels_hate = label_ids[0]
        labels_misogyny = label_ids[1]
    else:
        # Fallback if array [Batch, 2]
        labels_hate = label_ids[:, 0]
        labels_misogyny = label_ids[:, 1]

    # --- Calculate predictions (Sigmoid > 0.5) ---
    # Use flatten() to ensure we have 1D arrays
    # Note: Since BCEWithLogits, (logits > 0) is equivalent to sigmoid(logits) > 0.5
    preds_hate = (logits_hate > 0).astype(int).flatten()
    preds_misogyny = (logits_misogyny > 0).astype(int).flatten()
    
    labels_hate = labels_hate.flatten()
    labels_misogyny = labels_misogyny.flatten()
    
    # Calculate metrics
    acc_hate = accuracy_score(labels_hate, preds_hate)
    f1_hate = f1_score(labels_hate, preds_hate, zero_division=0)
    
    mask = labels_misogyny != -1.0
    if mask.sum() > 0:
        f1_misogyny = f1_score(labels_misogyny[mask], preds_misogyny[mask], zero_division=0)
    else:
        f1_misogyny = 0.0
        
    return {
        "acc_hate": acc_hate,
        "f1_hate": f1_hate,
        "f1_misogyny": f1_misogyny
    }

# MAIN RUN
print("--- STARTING TRIAL 2 (AWS CLOUD OPTIMIZED - FINAL) ---")

if torch.cuda.is_available():
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: Using CPU!")

# Load Data
df = pd.read_csv("train_processed.csv")
# Ensure that the columns are numeric
df['label_hate'] = pd.to_numeric(df['label_hate'], errors='coerce').fillna(0).astype(int)
df['label_misogyny'] = pd.to_numeric(df['label_misogyny'], errors='coerce').fillna(-1).astype(float) # Float because of -1.0

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['cleaned_text'].tolist(), 
    df[['label_hate', 'label_misogyny']].values, 
    test_size=0.2, random_state=SEED
)

# Tokenize
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=MAX_LENGTH)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=MAX_LENGTH)

train_dataset = MultitaskDataset(train_encodings, train_labels[:, 0], train_labels[:, 1])
val_dataset = MultitaskDataset(val_encodings, val_labels[:, 0], val_labels[:, 1])

# Initialize model
model = DistilBertForMultitask.from_pretrained(MODEL_NAME)

# Args
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    dataloader_num_workers=4,
    fp16=True, # Uses GPU Tensor Cores
    
    # IMPORTANT: So that 'labels_hate' etc. are passed to compute_loss
    remove_unused_columns=False,
    label_names=["labels_hate", "labels_misogyny"],
    
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="loss",  # Remains so, since we now have eval_loss
    logging_dir=f"{OUTPUT_DIR}/logs",
    logging_steps=10,
    save_total_limit=1,
    report_to="none"
)

# Trainer Setup
trainer = MultitaskTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# Start
trainer.train()

# Save
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("CLOUD TRAINING COMPLETE!")