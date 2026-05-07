"""
Stretch Assignment: Cross-Lingual Embedding Comparison (English vs. Arabic)
Model: bert-base-multilingual-cased
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

def extract_embeddings(texts, tokenizer_obj, model_obj):
    """
    Extracts mean-pooled embeddings using Multilingual BERT.
    """
    embeddings = []
    model_obj.eval()

    for text in texts:
        inputs = tokenizer_obj(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        with torch.no_grad():
            outputs = model_obj(**inputs)

        last_hidden_state = outputs.last_hidden_state
        attention_mask = inputs['attention_mask']
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()

        sum_embeddings = torch.sum(last_hidden_state * mask, 1)
        sum_mask = torch.clamp(mask.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask

        embeddings.append(mean_pooled.numpy().flatten())

    return np.array(embeddings)

def run_stretch_analysis():
    # 1. Load Dataset
    try:
        df = pd.read_csv("data/climate_articles.csv")
    except FileNotFoundError:
        print("Error: data/climate_articles.csv not found.")
        return

    # 2. Select 10 English and 10 Arabic texts
    en_texts = df[df['language'] == 'en']['text'].head(10).tolist()
    ar_texts = df[df['language'] == 'ar']['text'].head(10).tolist()

    # Define labels properly
    en_labels = [f"[EN] {t[:37]}..." for t in en_texts]
    ar_labels = [f"[AR] {t[:37]}..." for t in ar_texts]
    full_labels = en_labels + ar_labels

    # 3. Load Multilingual BERT
    print("Loading bert-base-multilingual-cased model...")
    model_name = "bert-base-multilingual-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    # 4. Extract Embeddings
    print("Extracting embeddings for cross-lingual analysis...")
    embeddings = extract_embeddings(en_texts + ar_texts, tokenizer, model)

    # 5. Compute Cosine Similarity Matrix
    sim_matrix = cosine_similarity(embeddings)

    # --- VISUALIZATION 1: Full 20x20 Matrix ---
    print("Generating Heatmap 1: Full 20x20 Matrix...")
    plt.figure(figsize=(14, 10))
    sns.heatmap(sim_matrix, xticklabels=full_labels, yticklabels=full_labels, annot=False, cmap='YlGnBu')
    plt.title("Cross-Lingual Similarity: Full 20x20 Matrix (EN & AR)")
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig("cross_lingual_heatmap_full.png")
    plt.close()

    # --- VISUALIZATION 2: Focused 10x10 (EN vs AR only) ---
    print("Generating Heatmap 2: Focused EN vs AR...")
    # Rows 0-9 are English, Columns 10-19 are Arabic
    en_ar_submatrix = sim_matrix[:10, 10:]

    plt.figure(figsize=(14, 9))
    sns.heatmap(en_ar_submatrix,
                xticklabels=ar_labels,
                yticklabels=en_labels,
                annot=True, fmt=".2f", cmap="YlOrRd",
                vmin=0.5, vmax=1.0, linewidths=0.5)

    plt.title("Cross-Lingual Cosine Similarity: English vs Arabic Climate Texts\n(Focused Subset)", fontsize=13, pad=15)
    plt.xlabel("Arabic Texts (AR)", fontsize=11)
    plt.ylabel("English Texts (EN)", fontsize=11)
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig("stretch_heatmap_focused.png", dpi=150)
    plt.close()

    print(":white_check_mark: Successfully saved two images:")
    print("   1. cross_lingual_heatmap_full.png")
    print("   2. stretch_heatmap_focused.png")

if __name__ == "__main__":
    run_stretch_analysis()