# evaluate_trial_1.py
# This script evaluates the model for Trial 1 (Optimized version).
# It generates predictions, metrics, and all required visualizations/reports.
# Only cm_hate and cm_misogyny are generated (no head_a/head_b duplicates).
# Learning curves are searched in root or checkpoints.
# Error analysis includes False Positives for both tasks.

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # Suppress tokenizer warnings

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, classification_report,
    f1_score, accuracy_score, precision_score, recall_score
)
from transformers import DistilBertTokenizerFast, Trainer
from torch.utils.data import Dataset
from model_architecture import DistilBertForMultitask


# CONFIGURATION
MODEL_PATH = "./german_hate_model_v1"
DATA_PATH = "train_processed.csv"
OUTPUT_DIR = "./evaluation_results_trial_1"
SEED = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)


class MultitaskDataset(Dataset):
    def __init__(self, encodings, labels_hate, labels_misogyny, texts):
        self.encodings = encodings
        self.labels_hate = labels_hate
        self.labels_misogyny = labels_misogyny
        self.texts = np.array(texts)  # Fixed: Convert to np.array for boolean indexing

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels_hate'] = torch.tensor(self.labels_hate[idx], dtype=torch.float)
        item['labels_misogyny'] = torch.tensor(self.labels_misogyny[idx], dtype=torch.float)
        return item

    def __len__(self):
        return len(self.labels_hate)


def calculate_confidence_interval(y_true, y_pred, metric_func, n_bootstraps=1000, rng_seed=42):
    rng = np.random.RandomState(rng_seed)
    bootstrapped_scores = []
    for i in range(n_bootstraps):
        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = metric_func(y_true[indices], y_pred[indices], zero_division=0)
        bootstrapped_scores.append(score)
    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()
    return sorted_scores[int(0.025 * len(sorted_scores))], sorted_scores[int(0.975 * len(sorted_scores))]


def main():
    print("STARTING EVALUATION: TRIAL 1 (OPTIMIZED)")

    if not os.path.exists(DATA_PATH):
        print(f"ERROR: File {DATA_PATH} not found.")
        return

    df = pd.read_csv(DATA_PATH)
    df['label_hate'] = pd.to_numeric(df['label_hate'], errors='coerce').fillna(0).astype(int)
    df['label_misogyny'] = pd.to_numeric(df['label_misogyny'], errors='coerce').fillna(-1).astype(float)

    _, val_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df['label_hate'])
    print(f"Validation Set Size: {len(val_df)}")

    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_PATH)
        model = DistilBertForMultitask.from_pretrained(MODEL_PATH)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    encodings = tokenizer(val_df['cleaned_text'].tolist(), truncation=True, padding=True, max_length=128)
    dataset = MultitaskDataset(
        encodings,
        val_df['label_hate'].values,
        val_df['label_misogyny'].values,
        val_df['cleaned_text'].tolist()
    )

    print("Generating predictions...")
    trainer = Trainer(model=model)
    raw_preds = trainer.predict(dataset)

    if isinstance(raw_preds.predictions, tuple):
        logits_hate = raw_preds.predictions[0]
        logits_misogyny = raw_preds.predictions[1]
    else:
        logits_hate = raw_preds.predictions[:, 0]
        logits_misogyny = raw_preds.predictions[:, 1]

    probs_hate = 1 / (1 + np.exp(-logits_hate))
    probs_misogyny = 1 / (1 + np.exp(-logits_misogyny))

    preds_hate = (probs_hate > 0.5).astype(int)
    preds_misogyny = (probs_misogyny > 0.5).astype(int)

    y_hate = val_df['label_hate'].values
    y_misogyny = val_df['label_misogyny'].values

    mask_miso = y_misogyny != -1
    y_miso_valid = y_misogyny[mask_miso].astype(int)
    preds_miso_valid = preds_misogyny[mask_miso]
    probs_miso_valid = probs_misogyny[mask_miso]

    # Save Predictions
    results_df = val_df.copy()
    results_df['pred_hate'] = preds_hate
    results_df['prob_hate'] = probs_hate
    results_df['pred_misogyny'] = preds_misogyny
    results_df['prob_misogyny'] = probs_misogyny
    results_df.to_csv(f"{OUTPUT_DIR}/predictions_trial_1.csv", index=False)

    # Learning Curves (search in root and checkpoints)
    print("Generating learning curves...")
    state_paths = [f"{MODEL_PATH}/trainer_state.json"] + [
        f"{MODEL_PATH}/{d}/trainer_state.json"
        for d in os.listdir(MODEL_PATH) if 'checkpoint' in d
    ]
    history = None
    for path in state_paths:
        if os.path.exists(path):
            with open(path, "r") as f:
                history = json.load(f)
            print(f"Loaded trainer_state.json from {path}")
            break

    if history:
        log_history = history['log_history']
        train_loss = [x['loss'] for x in log_history if 'loss' in x]
        val_loss = [x['eval_loss'] for x in log_history if 'eval_loss' in x]

        # Robuste Extraktion der F1-Metriken mit Fallback auf beide Namenskonventionen
        val_f1_hate = []
        val_f1_miso = []

        for entry in log_history:
            if 'eval_loss' in entry:
                # Versuche beide möglichen Key-Namen
                f1_hate = entry.get('eval_f1_hate') or entry.get('eval_hate_f1')
                f1_miso = entry.get('eval_f1_misogyny') or entry.get('eval_misogyny_f1')

                if f1_hate is not None:
                    val_f1_hate.append(f1_hate)
                if f1_miso is not None:
                    val_f1_miso.append(f1_miso)

        # Debugging-Ausgabe (kann später entfernt werden)
        print("Found Val F1 Hate values:", val_f1_hate)
        print("Found Val F1 Misogyny values:", val_f1_miso)

        # Full plot with all curves
        plt.figure(figsize=(12, 6))
        if train_loss:
            plt.plot(train_loss, label='Training Loss')
        if val_loss:
            plt.plot(val_loss, label='Val Loss')
        if val_f1_hate:
            plt.plot(val_f1_hate, label='Val F1 Hate')
        if val_f1_miso:
            plt.plot(val_f1_miso, label='Val F1 Misogyny')
        plt.title('Trial 1: Learning Curves')
        plt.xlabel('Steps/Epochs')
        plt.ylabel('Value')
        plt.legend()
        plt.savefig(f"{OUTPUT_DIR}/learning_curve_full.png")
        plt.close()

        # Zoomed plot without Training Loss
        if val_loss or val_f1_hate or val_f1_miso:
            plt.figure(figsize=(12, 6))
            if val_loss:
                plt.plot(val_loss, label='Val Loss')
            if val_f1_hate:
                plt.plot(val_f1_hate, label='Val F1 Hate')
            if val_f1_miso:
                plt.plot(val_f1_miso, label='Val F1 Misogyny')
            plt.title('Trial 1: Learning Curves (Val Only - Zoomed)')
            plt.xlabel('Steps/Epochs')
            plt.ylabel('Value')
            plt.ylim(0, 1.5)
            plt.legend()
            plt.savefig(f"{OUTPUT_DIR}/learning_curve_val_zoomed.png")
            plt.close()
    else:
        print("No trainer_state.json found – skipping learning curves.")


    # Confusion Matrices
    def plot_cm(y_true, y_pred, title, filename):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(f"{OUTPUT_DIR}/{filename}")
        plt.close()

    plot_cm(y_hate, preds_hate, "Trial 1: Confusion Matrix (Hate Speech)", "cm_hate.png")
    if mask_miso.sum() > 0:
        plot_cm(y_miso_valid, preds_miso_valid, "Trial 1: Confusion Matrix (Misogyny)", "cm_misogyny.png")


    # Precision-Recall Curves
    def plot_pr_curve(y_true, probs, title, filename):
        precision, recall, _ = precision_recall_curve(y_true, probs)
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, marker='.')
        plt.title(title)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.savefig(f"{OUTPUT_DIR}/{filename}")
        plt.close()

    plot_pr_curve(y_hate, probs_hate, "Trial 1: PR Curve (Hate)", "pr_curve_hate.png")
    if mask_miso.sum() > 0:
        plot_pr_curve(y_miso_valid, probs_miso_valid, "Trial 1: PR Curve (Misogyny)", "pr_curve_misogyny.png")


    # Validation Performance Bar Chart
    metrics = {
        'Acc Hate': accuracy_score(y_hate, preds_hate),
        'F1 Hate': f1_score(y_hate, preds_hate, zero_division=0),
        'Prec Hate': precision_score(y_hate, preds_hate, zero_division=0),
        'Rec Hate': recall_score(y_hate, preds_hate, zero_division=0)
    }
    if mask_miso.sum() > 0:
        metrics.update({
            'Acc Misogyny': accuracy_score(y_miso_valid, preds_miso_valid),
            'F1 Misogyny': f1_score(y_miso_valid, preds_miso_valid, zero_division=0),
            'Prec Misogyny': precision_score(y_miso_valid, preds_miso_valid, zero_division=0),
            'Rec Misogyny': recall_score(y_miso_valid, preds_miso_valid, zero_division=0)
        })

    plt.figure(figsize=(12, 6))
    pd.Series(metrics).plot(kind='bar')
    plt.title('Trial 1: Validation Performance')
    plt.ylabel('Score')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/val_performance.png")
    plt.close()


    # Class Distribution
    plt.figure(figsize=(8, 6))
    sns.countplot(x=val_df['label_hate'])
    plt.title('Trial 1: Class Distribution Hate')
    plt.savefig(f"{OUTPUT_DIR}/class_distribution_hate.png")
    plt.close()

    if mask_miso.sum() > 0:
        plt.figure(figsize=(8, 6))
        sns.countplot(x=val_df['label_misogyny'][mask_miso])
        plt.title('Trial 1: Class Distribution Misogyny')
        plt.savefig(f"{OUTPUT_DIR}/class_distribution_misogyny.png")
        plt.close()


    # Confidence Intervals Bar with Error Bars
    f1_h = f1_score(y_hate, preds_hate, zero_division=0)
    low_h, high_h = calculate_confidence_interval(y_hate, preds_hate, f1_score)

    f1_m = f1_score(y_miso_valid, preds_miso_valid, zero_division=0) if mask_miso.sum() > 0 else 0
    low_m, high_m = calculate_confidence_interval(y_miso_valid, preds_miso_valid, f1_score) if mask_miso.sum() > 0 else (0, 0)

    ci_df = pd.DataFrame({
        'Task': ['Hate', 'Misogyny'],
        'F1': [f1_h, f1_m],
        'Lower': [low_h, low_m],
        'Upper': [high_h, high_m]
    })

    plt.figure(figsize=(8, 6))
    plt.bar(ci_df['Task'], ci_df['F1'], yerr=[ci_df['F1'] - ci_df['Lower'], ci_df['Upper'] - ci_df['F1']])
    plt.title('Trial 1: F1 with 95% CI')
    plt.ylabel('F1 Score')
    plt.savefig(f"{OUTPUT_DIR}/ci_f1.png")
    plt.close()


    # Report with full Error Analysis (TP, TN, FP, FN)
    with open(f"{OUTPUT_DIR}/evaluation_report_trial_1.txt", "w") as f:
        f.write("EVALUATION REPORT: TRIAL 1 (OPTIMIZED)\n\n")
        f.write("Task A: Hate Speech\n")
        f.write(classification_report(y_hate, preds_hate, zero_division=0))
        f.write(f"Hate F1 CI: [{low_h:.4f}, {high_h:.4f}]\n\n")

        if mask_miso.sum() > 0:
            f.write("Task B: Misogyny\n")
            f.write(classification_report(y_miso_valid, preds_miso_valid, zero_division=0))
            f.write(f"Misogyny F1 CI: [{low_m:.4f}, {high_m:.4f}]\n\n")

        # Error Analysis Hate
        tp_hate = np.where((y_hate == 1) & (preds_hate == 1))[0][:5]
        tn_hate = np.where((y_hate == 0) & (preds_hate == 0))[0][:5]
        fp_hate = np.where((y_hate == 0) & (preds_hate == 1))[0][:5]
        fn_hate = np.where((y_hate == 1) & (preds_hate == 0))[0][:5]

        f.write("ERROR ANALYSIS - Hate Speech\n")
        f.write("True Positives (predicted hate, actually hate):\n")
        for i in tp_hate:
            f.write(f" - {dataset.texts[i]}\n")
        f.write("\nTrue Negatives (predicted neutral, actually neutral):\n")
        for i in tn_hate:
            f.write(f" - {dataset.texts[i]}\n")
        f.write("\nFalse Positives (predicted hate, actually neutral):\n")
        for i in fp_hate:
            f.write(f" - {dataset.texts[i]}\n")
        f.write("\nFalse Negatives (predicted neutral, actually hate):\n")
        for i in fn_hate:
            f.write(f" - {dataset.texts[i]}\n")

        # Error Analysis Misogyny
        if mask_miso.sum() > 0:
            valid_indices = np.where(mask_miso)[0]
            tp_miso = valid_indices[np.where((y_miso_valid == 1) & (preds_miso_valid == 1))[0][:5]]
            tn_miso = valid_indices[np.where((y_miso_valid == 0) & (preds_miso_valid == 0))[0][:5]]
            fp_miso = valid_indices[np.where((y_miso_valid == 0) & (preds_miso_valid == 1))[0][:5]]
            fn_miso = valid_indices[np.where((y_miso_valid == 1) & (preds_miso_valid == 0))[0][:5]]

            f.write("\n\nERROR ANALYSIS - Misogyny\n")
            f.write("True Positives (predicted misogyny, actually misogyny):\n")
            for i in tp_miso:
                f.write(f" - {dataset.texts[i]}\n")
            f.write("\nTrue Negatives (predicted neutral, actually neutral):\n")
            for i in tn_miso:
                f.write(f" - {dataset.texts[i]}\n")
            f.write("\nFalse Positives (predicted misogyny, actually neutral):\n")
            for i in fp_miso:
                f.write(f" - {dataset.texts[i]}\n")
            f.write("\nFalse Negatives (predicted neutral, actually misogyny):\n")
            for i in fn_miso:
                f.write(f" - {dataset.texts[i]}\n")

    print(f"Evaluation complete! Results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()