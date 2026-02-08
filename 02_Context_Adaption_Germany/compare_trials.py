# This script compares the predictions and probabilities from two model trials (Trial 1 and Trial 2)
# for both Hate and Misogyny tasks. It loads CSV files from evaluation results, filters out invalid labels (-1.0),
# performs statistical tests (McNemar's for classification differences and Wilcoxon's for confidence/errors),
# calculates mean errors to determine which trial performs better, and saves detailed results (tables, p-values,
# interpretations, and mean errors) to a folder named "Statistical Analysis" for reproducibility.
# It includes data consistency checks and handles edge cases, outputting to console and files.

import pandas as pd
import numpy as np
import os  # We import os to create directories and handle file paths for saving results.
from statsmodels.stats.contingency_tables import mcnemar
from scipy.stats import wilcoxon

def compare_task(y_true, pred1, pred2, prob1, prob2, task_name):
    # Here we handle invalid labels by creating a mask to exclude rows where y_true is -1.0,
    # as -1.0 indicates missing or invalid ground truth, ensuring tests use only valid data.
    mask = y_true != -1.0  # We compare to -1.0 since labels are floats in the CSVs.
    
    # Then, I check if there are at least 2 valid samples after masking; if not, we skip to avoid test errors.
    if np.sum(mask) < 2:
        print(f"Error: Too few valid samples for {task_name} after masking invalid labels!")
        return None  # We return None to indicate no results for this task, handled later for saving.
    
    # Now, we apply the mask to filter all arrays: y_true, predictions, and probabilities,
    # so that the statistical tests operate only on meaningful, valid pairs of data.
    y_true_masked = y_true[mask]
    pred1_masked = pred1[mask]
    pred2_masked = pred2[mask]
    prob1_masked = prob1[mask]
    prob2_masked = prob2[mask]
    
    # For McNemar's Test, I calculate correctness: whether each prediction matches the true label for each trial.
    correct1 = (pred1_masked == y_true_masked)
    correct2 = (pred2_masked == y_true_masked)
    
    # Then, I build the contingency table using crosstab to count agreements/disagreements in correctness,
    # and reindex to ensure it's always a 2x2 table, even if some combinations have zero counts.
    table = pd.crosstab(correct1, correct2).reindex(index=[True, False], columns=[True, False], fill_value=0)
    
    # We print the table for visibility, showing how often models agree or differ on being correct/incorrect.
    print(f"\n--- McNemar's Test Contingency Table ({task_name}) ---")
    print(table)
    
    # Now, we implement McNemar's test on the table to compute the p-value,
    # using exact=True for accuracy with potentially small sample sizes.
    result = mcnemar(table, exact=True)
    print(f"McNemar p-value: {result.pvalue:.5f}")
    
    # Then, I interpret the result: A p-value < 0.05 indicates a significant difference in model errors.
    mc_interpret = ">> Significant difference in model performance found!" if result.pvalue < 0.05 else ">> No significant difference found."
    print(mc_interpret)
    
    # For Wilcoxon's Test, I calculate the absolute errors in probabilities for each trial,
    # measuring how close the predicted probabilities are to the true labels.
    error1 = np.abs(prob1_masked - y_true_masked)
    error2 = np.abs(prob2_masked - y_true_masked)
    
    # Then, I calculate the mean errors for each trial to determine which one has lower average error,
    # indicating better predictive confidence (smaller mean error is better).
    mean_error1 = np.mean(error1)
    mean_error2 = np.mean(error2)
    print(f"Mean error Trial 1: {mean_error1:.4f}, Trial 2: {mean_error2:.4f}")
    
    # Now, I interpret the mean errors: Compare which trial has the lower mean to see which performs better.
    if mean_error1 < mean_error2:
        mean_interpret = ">> Trial 1 has lower average error (better confidence)."
    elif mean_error2 < mean_error1:
        mean_interpret = ">> Trial 2 has lower average error (better confidence)."
    else:
        mean_interpret = ">> Both trials have the same average error."
    print(mean_interpret)
    
    # We implement the Wilcoxon signed-rank test on the paired errors to get the statistic and p-value,
    # checking if one model has significantly better/worse confidence than the other.
    try:
        w_stat, w_p = wilcoxon(error1, error2)
        print(f"\n--- Wilcoxon Signed-Rank Test ({task_name}) ---")
        print(f"Statistic: {w_stat}, p-value: {w_p:.5f}")
        
        # Then, I interpret: p < 0.05 means significant difference in error magnitudes (confidence).
        w_interpret = ">> Significant difference in predictive confidence/errors." if w_p < 0.05 else ">> No significant difference in confidence errors."
        print(w_interpret)
    except ValueError as e:
        # Here we catch cases where errors are identical across models, which prevents Wilcoxon from computing.
        print(f"Wilcoxon failed: {e} (possibly identical errors)")
        w_stat, w_p, w_interpret = None, None, f"Wilcoxon failed: {e}"
    
    # Finally, we collect all results into a dictionary for easy saving later,
    # including table as string, p-values, interpretations, and mean errors.
    return {
        "task_name": task_name,
        "mc_table": table.to_string(),
        "mc_pvalue": result.pvalue,
        "mc_interpret": mc_interpret,
        "mean_error1": mean_error1,
        "mean_error2": mean_error2,
        "mean_interpret": mean_interpret,
        "w_stat": w_stat,
        "w_pvalue": w_p,
        "w_interpret": w_interpret
    }

def main():
    print("--- COMPARING TRIAL 1 VS TRIAL 2 ---")
    
    # Here we load the two CSV files from the evaluation directories,
    # using try-except to handle if the files are missing.
    try:
        df1 = pd.read_csv("./evaluation_results_trial_1/predictions_trial_1.csv")
        df2 = pd.read_csv("./evaluation_results_trial_2/predictions_trial_2.csv")
    except FileNotFoundError:
        print("Error: Run evaluate_trial_1.py and evaluate_trial_2.py first!")
        return
    
    # Then, I verify the DataFrames have the same number of rows to ensure they cover the same validation set.
    if len(df1) != len(df2):
        print("Error: CSVs have different lengths! Ensure they use the same data.")
        return
    
    # Now, we check if the cleaned_text columns match exactly, confirming the rows are aligned and comparable.
    if not all(df1['cleaned_text'] == df2['cleaned_text']):
        print("Error: Texts don't match between trials! Data mismatch.")
        return
    
    # Here we create the output folder "Statistical Analysis" if it doesn't exist,
    # using os.makedirs with exist_ok=True to avoid errors if it already exists.
    output_dir = "Statistical Analysis"
    os.makedirs(output_dir, exist_ok=True)
    
    # We collect results for both tasks into a list for saving,
    # by calling the helper function and storing the returned dictionaries.
    results = []
    
    # We compare the Misogyny task by extracting the relevant columns and calling the helper function.
    miso_result = compare_task(df1['label_misogyny'].values, df1['pred_misogyny'].values, df2['pred_misogyny'].values,
                               df1['prob_misogyny'].values, df2['prob_misogyny'].values, "Misogyny")
    if miso_result:
        results.append(miso_result)
    
    # Then, we compare the Hate task in the same way, extending the analysis to both tasks for completeness.
    hate_result = compare_task(df1['label_hate'].values, df1['pred_hate'].values, df2['pred_hate'].values,
                               df1['prob_hate'].values, df2['prob_hate'].values, "Hate")
    if hate_result:
        results.append(hate_result)
    
    # Now, we prepare a detailed string for the output file by iterating over results,
    # and formatting tables, p-values, mean errors, and interpretations similarly to console output.
    output_content = "STATISTICAL COMPARISON: TRIAL 1 vs TRIAL 2\n\n"
    for res in results:
        output_content += f"--- Results for {res['task_name']} ---\n"
        output_content += f"McNemar's Test Contingency Table:\n{res['mc_table']}\n"
        output_content += f"McNemar p-value: {res['mc_pvalue']:.5f}\n"
        output_content += f"{res['mc_interpret']}\n\n"
        output_content += f"Mean error Trial 1: {res['mean_error1']:.4f}, Trial 2: {res['mean_error2']:.4f}\n"
        output_content += f"{res['mean_interpret']}\n\n"
        if res['w_stat'] is not None:
            output_content += f"Wilcoxon Signed-Rank Test:\nStatistic: {res['w_stat']}, p-value: {res['w_pvalue']:.5f}\n"
            output_content += f"{res['w_interpret']}\n\n"
        else:
            output_content += f"{res['w_interpret']}\n\n"
    
    # Finally, we save the detailed content to a text file in the output folder,
    # using 'w' mode to overwrite if it exists, ensuring reproducibility.
    output_file = os.path.join(output_dir, "statistical_comparison_detailed.txt")
    with open(output_file, "w") as f:
        f.write(output_content)
    
    print(f"\nDetailed results saved to {output_file}")

if __name__ == "__main__":
    main()