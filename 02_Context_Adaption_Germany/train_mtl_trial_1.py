"""
TRAINING SCRIPT: TRIAL 1 (OPTIMIZED ADAPTATION)

This script trains the optimized Multi-Task Learning model (Trial 1).
It introduces methodological adaptations to address the specific challenges
of the German dataset (high class imbalance) and environmental constraints.


OBJECTIVE:
To demonstrate that adapting hyperparameters (Class Weighting, Early Stopping)
significantly outperforms the naive replication baseline (Trial 2).

CONFIGURATION (Scientific Adaptation):
- Architecture: DistilBERT (Base German) -> Chosen for efficiency (Green AI)
- Class Weights: ~14.17 (Dynamically Loaded) -> Critical adaptation for imbalanced data (0.6% Misogyny)
- Epochs: 4 (with Early Stopping) -> Prevents overfitting on small minority class
- Optimization Target: Combined F1-Score -> Prioritizes minority class performance over raw accuracy
"""

import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support
from datasets import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments, EarlyStoppingCallback
from codecarbon import EmissionsTracker
from model_architecture import DistilBertForMultitask

# REPRODUCIBILITY & HYPERPARAMETERS

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

MODEL_NAME = "distilbert-base-german-cased"
OUTPUT_DIR = "./german_hate_model_v1"

# Adapted Hyperparameters
# Reduced from 6 to 4 to prevent overfitting, controlled by EarlyStopping
EPOCHS = 4
# Adjusted to 32 for stability on standard hardware
BATCH_SIZE = 32
# Aligned with HEARTS paper benchmark
LEARNING_RATE = 2e-5

# DATA LOADERS & METRICS

def load_german_data(csv_path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['cleaned_text'])
    return df

def compute_multitask_metrics(eval_pred):
    """
    Computes metrics for both heads (Hate & Misogyny).
    Crucially, it computes the 'combined_score' (average F1) which is used
    as the optimization target for Early Stopping.
    """
    predictions, labels = eval_pred
    logits_hate, logits_misogyny = predictions
    
    # Convert logits to 0/1 predictions using Sigmoid
    preds_hate = (1 / (1 + np.exp(-logits_hate))) > 0.5
    preds_misogyny = (1 / (1 + np.exp(-logits_misogyny))) > 0.5
    
    labels_hate = labels[:, 0]
    labels_misogyny = labels[:, 1]

    # Metrics for Head A (Hate Speech)
    precision_h, recall_h, f1_h, _ = precision_recall_fscore_support(
        labels_hate, preds_hate, average='binary', zero_division=0
    )
    
    # Metrics for Head B (Misogyny) - With Masking for invalid labels (-1.0)
    mask = labels_misogyny != -1.0
    
    if mask.sum() > 0:
        precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
            labels_misogyny[mask], 
            preds_misogyny[mask], 
            average='binary',
            zero_division=0
        )
    else:
        f1_m = 0.0

    return {
        "hate_f1": f1_h,
        "hate_recall": recall_h,
        "misogyny_f1": f1_m,
        "misogyny_recall": recall_m,
        "combined_score": (f1_h + f1_m) / 2 
    }

# MAIN TRAINING FUNCTION

def train_german_mtl(train_csv, model_output_dir):
    
    # Class Weight Loading
    # Critical step: Load the weight calculated during preprocessing (approx 14.17).
    # This specifically addresses the 1:140 imbalance in the German dataset.
    try:
        with open("pos_weight_value.txt", "r") as f:
            calculated_weight = float(f.read().strip())
        print(f"Loaded calculated class weight: {calculated_weight}")
    except FileNotFoundError:
        print("Warning: pos_weight_value.txt not found. Using default 14.17.")
        calculated_weight = 14.17

    # Emissions Tracking
    tracker = EmissionsTracker(project_name="german_hate_trial_1", log_level="error")
    tracker.start()

    # Data Preparation
    print(f"Loading data from {train_csv}...")
    df = load_german_data(train_csv)
    
    # Stratified split to ensure validation set represents the minority class
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['label_hate'])
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        tokenized = tokenizer(examples["cleaned_text"], padding="max_length", truncation=True, max_length=128)
        labels_tensor = np.stack([examples["label_hate"], examples["label_misogyny"]], axis=1)
        tokenized["labels"] = labels_tensor.tolist()
        return tokenized

    print("Tokenizing data...")
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_val = val_dataset.map(tokenize_function, batched=True)
    
    cols_to_keep = ['input_ids', 'attention_mask', 'labels']
    tokenized_train.set_format(type='torch', columns=cols_to_keep)
    tokenized_val.set_format(type='torch', columns=cols_to_keep)

    # Model Initialization
    # Initialize WITH the calculated pos_weight (Adaptation #1)
    print("Initializing Multi-Task Model with Optimized Weights...")
    model = DistilBertForMultitask.from_pretrained(MODEL_NAME, pos_weight_value=calculated_weight)
    
    # Training Arguments
    training_args = TrainingArguments(
        output_dir=model_output_dir,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        

        dataloader_num_workers=0,

        # Evaluation Strategy
        eval_strategy="epoch",
        save_strategy="epoch",
        
        # Model Selection Logic (Adaptation #2)
        # Instead of saving the model with lowest Loss (Trial 2), we save the model
        # with the highest Combined F1 Score. This ensures we don't save a model
        # that ignores the minority class just to minimize loss.
        load_best_model_at_end=True,
        metric_for_best_model="combined_score",
        
        logging_dir='./logs',
        run_name="trial_1_optimized",
        remove_unused_columns=False,
        report_to="none"
    )
    
    # Trainer Initialization with Early Stopping (Adaptation #3)
    # Stops training if 'combined_score' doesn't improve for 2 epochs.
    # Prevents overfitting and saves energy.
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        compute_metrics=compute_multitask_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )

    # Start Training
    print("Starting Training (Trial 1 - Optimized)...")
    trainer.train()
    
    # Save Artifacts
    trainer.save_model(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)
    
    emissions = tracker.stop()
    print(f"Training finished. Optimized model saved to {model_output_dir}")
    print(f"Estimated CO2 emissions: {emissions} kg")

if __name__ == "__main__":
    train_german_mtl("train_processed.csv", "./german_hate_model_v1")