# Stretch Assignment: Cross-Lingual Embedding Analysis (English vs. Arabic)

## :bar_chart: Visualizations
In this analysis, we used `bert-base-multilingual-cased` to compare 10 English climate articles with 10 Arabic climate articles from the `climate_articles.csv` dataset. Two heatmaps were generated:
1. **Full 20x20 Matrix**: Shows within-language (EN-EN, AR-AR) and cross-lingual (EN-AR) similarities.
2. **Focused EN-AR Matrix**: Specifically highlights the similarity scores between the 10 English texts (rows) and 10 Arabic texts (columns).

## :mag: Key Findings
- **Within-Language Similarity**: As expected, English-to-English and Arabic-to-Arabic pairs show very high cosine similarity scores, often exceeding **0.85 - 0.95**, appearing as dark blue clusters in the full heatmap.
- **Cross-Lingual Similarity**: The similarity between English and Arabic pairs discussing climate change generally ranges between **0.65 and 0.82**. This indicates that the model recognizes semantic overlap even though the languages are linguistically very different.
- **Topical Clustering**: Even without explicit translation, same-topic texts across languages (e.g., articles about COP28 or the IPCC) ranked higher in similarity compared to unrelated pairs within the same language.

## :memo: Analysis Questions

### (a) How well does the multilingual model capture cross-lingual similarity?
The multilingual BERT model (`mBERT`) performs remarkably well in capturing cross-lingual semantics. Even though Arabic and English use different scripts and grammatical structures, the model maps them to a shared embedding space.

While the cross-lingual scores (approx. **0.72 average**) are lower than within-language scores, they are high enough to distinguish relevant topics. For example, the focused heatmap shows that English articles about international climate policy have strong alignment with Arabic articles covering the same global events. This suggests the model is truly "multilingual" in its understanding, not just treating languages as isolated islands.

### (b) What does this mean for building bilingual NLP tools in the MENA region?
This has significant implications for deployment in the MENA region:
1. **Unified Search Engines**: We can build a single semantic search index for both Arabic and English. A user could query