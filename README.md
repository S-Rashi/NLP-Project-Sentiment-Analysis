# Sentiment Analysis of Product Reviews

**CSA4028 – Natural Language Processing | VIT Bhopal University**  
**Author:** Rashi Sahu (23BAI10779) | Winter Semester 2025-2026

---

## Overview

This project implements a complete NLP pipeline to automatically classify Amazon product reviews as **Positive**, **Negative**, or **Neutral** using:

- Text preprocessing (tokenization, lemmatization, stopword removal, TF-IDF)
- Four ML classifiers: Logistic Regression, Naive Bayes, LinearSVC, Random Forest
- Visualization: Confusion matrix, model comparison chart, word clouds

Best result: **Logistic Regression — 89.2% accuracy**

---

## Project Structure

```
sentiment_analysis_nlp/
│
├── data/
│   └── amazon_reviews.csv       ← Place dataset here (see below)
│
├── notebooks/
│   └── sentiment_analysis.ipynb ← Interactive Jupyter notebook
│
├── outputs/                     ← Auto-generated visualizations
│   ├── confusion_matrix.png
│   ├── model_comparison.png
│   └── wordclouds.png
│
├── sentiment_analysis.py        ← Main Python script
├── requirements.txt
└── README.md
```

---

## Dataset

**Amazon Product Reviews Dataset**

Download from Kaggle:  
🔗 **https://www.kaggle.com/datasets/bittlingmayer/amazonreviews**

Or use this alternative (multi-category, 10K sample friendly):  
🔗 **https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews**

### After downloading

1. Rename or prepare the CSV so it has exactly **two columns**:
   - `rating` — integer from 1 to 5
   - `review_text` — the review string

2. Place the file at `data/amazon_reviews.csv`

> **Tip for Google Colab:** Upload directly or mount your Google Drive.  
> The notebook also works 100% on Colab without any local setup.

---

## Setup & Run

### Option A — Local (Python)

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp

# 2. Create a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add the dataset (see Dataset section above)

# 5. Run the script
python sentiment_analysis.py
```

### Option B — Jupyter Notebook

```bash
jupyter lab
# Open notebooks/sentiment_analysis.ipynb
```

### Option C — Google Colab

1. Upload `notebooks/sentiment_analysis.ipynb` to [colab.research.google.com](https://colab.research.google.com)
2. Upload your `amazon_reviews.csv` to the Colab session storage
3. Change `DATA_PATH` in the first cell to `'amazon_reviews.csv'`
4. Run all cells

---

## Results

| Model               | Accuracy | Precision | Recall | F1-Score |
|---------------------|----------|-----------|--------|----------|
| Logistic Regression | **89.2%** | 0.89 | 0.89 | 0.89 |
| SVM (LinearSVC)     | 88.5%    | 0.88 | 0.88 | 0.88 |
| Multinomial NB      | 85.7%    | 0.86 | 0.85 | 0.85 |
| Random Forest       | 84.3%    | 0.84 | 0.84 | 0.84 |

---

## Key Fixes Applied to Original Code

| # | Issue | Fix |
|---|-------|-----|
| 1 | `nltk.download()` printed verbose logs | Added `quiet=True` to all downloads |
| 2 | `omw-1.4` not downloaded | Added — required by `WordNetLemmatizer` in NLTK ≥ 3.8 |
| 3 | No null-check on CSV columns | Added `dropna` + numeric coercion for `rating` |
| 4 | Missing column validation | Raises clear `ValueError` if CSV doesn't have required columns |
| 5 | `plt.ylim(75, 95)` clips bars >95% | Changed to `ylim(75, 100)` |
| 6 | Word cloud crashes on empty corpus | Added guard for empty positive/negative text |
| 7 | All outputs saved to root dir | Changed to `outputs/` folder |
| 8 | No `FileNotFoundError` message | Added descriptive error pointing to README |

---

## Dependencies

See `requirements.txt`. Main libraries:

- `nltk` — tokenization, stopwords, lemmatization
- `scikit-learn` — ML models, TF-IDF, metrics
- `wordcloud` — word cloud generation
- `matplotlib` / `seaborn` — visualizations

---

## License

MIT License — free to use for academic and personal projects.
