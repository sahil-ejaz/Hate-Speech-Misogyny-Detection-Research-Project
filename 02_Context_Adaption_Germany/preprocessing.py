import pandas as pd
import re
import numpy as np
import html
from sklearn.model_selection import train_test_split

def clean_text_german(text):
    if pd.isna(text): return ""
    text = html.unescape(str(text))
    text = re.sub(r'\bLINK\b|<\w*LINK\w*>', '', text, flags=re.IGNORECASE)
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'#', ' ', text)
    text = re.sub(r'@\w+', '@USER', text)
    return re.sub(r'\s+', ' ', text).strip()

# Loading the datasets
df_superset = pd.read_csv("de_hf_112024.csv", engine='python', on_bad_lines='skip', encoding='utf-8')
df_gmhp7k = pd.read_csv("misogynistic_hatespeech_phase3.csv", encoding='utf-8')

# Processing the Superset dataset
df_sup = df_superset.rename(columns={'text': 'cleaned_text', 'dataset': 'origin_source'})
df_sup['cleaned_text'] = df_sup['cleaned_text'].astype(str).apply(clean_text_german)
df_sup['label_hate'] = df_sup['labels'].fillna(0).astype(float)
df_sup['label_misogyny'] = -1.0
df_sup = df_sup[['cleaned_text', 'label_hate', 'label_misogyny', 'origin_source']]

# Processing the GMHP7k dataset
df_gm = df_gmhp7k.rename(columns={'review_text': 'cleaned_text'})
df_gm['origin_source'] = 'gmhp7k_specialized'
df_gm['cleaned_text'] = df_gm['cleaned_text'].astype(str).apply(clean_text_german)
df_gm['label_hate'] = np.where(df_gm['m_hs'] == 1, 0.0, df_gm['hs'].astype(float))
df_gm['label_misogyny'] = df_gm['m_hs'].astype(float)
df_gm = df_gm[['cleaned_text', 'label_hate', 'label_misogyny', 'origin_source']]

# Merging the datasets, deduplicating and filtering the datasets for cleanliness 
df_combined = pd.concat([df_sup, df_gm], ignore_index=True)
df_combined = df_combined.drop_duplicates(subset=['cleaned_text'])
df_combined = df_combined[df_combined['cleaned_text'].str.len() > 3]

# Calculating the class weights for the misogyny classification
misogyny_valid = df_combined[df_combined['label_misogyny'] != -1.0]
pos_weight_value = len(misogyny_valid[misogyny_valid['label_misogyny'] == 0]) / len(misogyny_valid[misogyny_valid['label_misogyny'] == 1])

# Train/Test split
train_df, test_df = train_test_split(df_combined, test_size=0.2, stratify=df_combined['label_hate'], random_state=42)

# Saving the files
train_df.to_csv("train_processed.csv", index=False)
test_df.to_csv("test_processed.csv", index=False)
with open("pos_weight_value.txt", "w") as f:
    f.write(str(pos_weight_value))

print(f"Preprocessing complete. Train: {len(train_df)}, Test: {len(test_df)}, POS_WEIGHT: {pos_weight_value:.2f}")
