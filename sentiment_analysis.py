# ============================================================
# Sentiment Analysis of Product Reviews
# CSA4028 - Natural Language Processing
# Author: Rashi Sahu (23BAI10779)
# VIT Bhopal University
# ============================================================

# Step 1: Import Libraries
import os
import pandas as pd
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix)
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Create outputs directory if it doesn't exist
os.makedirs("outputs", exist_ok=True)

# Download NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt_tab', quiet=True)          # FIX: added quiet=True to suppress verbose logs
nltk.download('omw-1.4', quiet=True)            # FIX: needed by WordNetLemmatizer in newer NLTK

# ─────────────────────────────────────────────────────────────
# Step 2: Load Dataset
# ─────────────────────────────────────────────────────────────
# Expected CSV columns: 'rating' (int 1-5) and 'review_text' (str)
# Dataset: Amazon Product Reviews (see README for download link)

DATA_PATH = "data/amazon_reviews.csv"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found at '{DATA_PATH}'.\n"
        "Please download it from Kaggle and place it at data/amazon_reviews.csv.\n"
        "See README.md for the exact download link and instructions."
    )

df = pd.read_csv(DATA_PATH)

# FIX: Validate required columns exist before proceeding
required_cols = {'rating', 'review_text'}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(
        f"Missing columns in dataset: {missing}.\n"
        "Your CSV must have 'rating' (1-5) and 'review_text' columns.\n"
        "If your columns have different names, rename them accordingly."
    )

# FIX: Drop rows where review_text or rating is null
df.dropna(subset=['review_text', 'rating'], inplace=True)
# FIX: Ensure rating is numeric
df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
df.dropna(subset=['rating'], inplace=True)

print(f"Dataset Shape: {df.shape}")
print(df.head())

# ─────────────────────────────────────────────────────────────
# Step 3: Label Sentiments based on Star Ratings
# ─────────────────────────────────────────────────────────────

def label_sentiment(rating):
    if rating >= 4:
        return 'Positive'
    elif rating <= 2:
        return 'Negative'
    else:
        return 'Neutral'

df['sentiment'] = df['rating'].apply(label_sentiment)

print('\nSentiment Distribution:')
print(df['sentiment'].value_counts())

# ─────────────────────────────────────────────────────────────
# Step 4: Text Preprocessing
# ─────────────────────────────────────────────────────────────

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Retain negation words (they carry sentiment value)
negation_words = {'not', 'no', 'never', 'neither', 'nobody',
                  'nothing', 'nowhere', 'nor', 'cannot'}
stop_words = stop_words - negation_words

def preprocess_text(text):
    text = str(text).lower()                         # Lowercase
    text = re.sub(r'<.*?>', '', text)                # Remove HTML tags
    text = re.sub(r'[^a-zA-Z\s]', '', text)         # Remove punctuation/numbers
    tokens = word_tokenize(text)                     # Tokenize
    tokens = [lemmatizer.lemmatize(w) for w in tokens
              if w not in stop_words and len(w) > 2]
    return ' '.join(tokens)

df['cleaned_text'] = df['review_text'].apply(preprocess_text)

print('\nSample Cleaned Text:')
print(df[['review_text', 'cleaned_text']].head())

# ─────────────────────────────────────────────────────────────
# Step 5: Feature Extraction using TF-IDF
# ─────────────────────────────────────────────────────────────

tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
X = tfidf.fit_transform(df['cleaned_text'])
y = df['sentiment']

print(f'\nFeature Matrix Shape: {X.shape}')

# ─────────────────────────────────────────────────────────────
# Step 6: Train-Test Split (stratified)
# ─────────────────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f'Training set: {X_train.shape[0]} samples')
print(f'Test set: {X_test.shape[0]} samples')

# ─────────────────────────────────────────────────────────────
# Step 7: Train and Evaluate Models
# ─────────────────────────────────────────────────────────────

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Naive Bayes': MultinomialNB(),
    'SVM (Linear)': LinearSVC(max_iter=2000),    # FIX: original report used LinearSVC which is correct (not SVC with kernel)
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f'\n{"="*50}')
    print(f'{name} - Accuracy: {acc:.4f}')
    print(f'{"="*50}')
    print(classification_report(y_test, y_pred))

# ─────────────────────────────────────────────────────────────
# Step 8: Confusion Matrix for Best Model (Logistic Regression)
# ─────────────────────────────────────────────────────────────

best_model = LogisticRegression(max_iter=1000)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred_best,
                      labels=['Positive', 'Negative', 'Neutral'])

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Positive', 'Negative', 'Neutral'],
            yticklabels=['Positive', 'Negative', 'Neutral'])
plt.title('Confusion Matrix - Logistic Regression')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix.png', dpi=150)
plt.show()
print("Saved: outputs/confusion_matrix.png")

# ─────────────────────────────────────────────────────────────
# Step 9: Model Comparison Chart
# ─────────────────────────────────────────────────────────────

plt.figure(figsize=(10, 6))
models_list = list(results.keys())
acc_list = [results[m] * 100 for m in models_list]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']

bars = plt.bar(models_list, acc_list, color=colors)
for bar, acc in zip(bars, acc_list):
    plt.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.3,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy (%)')
plt.ylim(75, 100)    # FIX: changed upper limit from 95 to 100 to avoid clipping bars that exceed 95%
plt.tight_layout()
plt.savefig('outputs/model_comparison.png', dpi=150)
plt.show()
print("Saved: outputs/model_comparison.png")

# ─────────────────────────────────────────────────────────────
# Step 10: Word Cloud Visualization
# ─────────────────────────────────────────────────────────────

positive_text = ' '.join(df[df['sentiment'] == 'Positive']['cleaned_text'])
negative_text = ' '.join(df[df['sentiment'] == 'Negative']['cleaned_text'])

# FIX: Guard against empty text (e.g. if dataset has no positive/negative rows)
if not positive_text.strip() or not negative_text.strip():
    print("Warning: Not enough text to generate word clouds. Skipping.")
else:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    wc_pos = WordCloud(width=800, height=400, background_color='white',
                       colormap='Greens').generate(positive_text)
    axes[0].imshow(wc_pos, interpolation='bilinear')
    axes[0].set_title('Positive Reviews - Word Cloud', fontsize=14)
    axes[0].axis('off')

    wc_neg = WordCloud(width=800, height=400, background_color='white',
                       colormap='Reds').generate(negative_text)
    axes[1].imshow(wc_neg, interpolation='bilinear')
    axes[1].set_title('Negative Reviews - Word Cloud', fontsize=14)
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig('outputs/wordclouds.png', dpi=150)
    plt.show()
    print("Saved: outputs/wordclouds.png")

# ─────────────────────────────────────────────────────────────
# Step 11: Test with Custom Reviews
# ─────────────────────────────────────────────────────────────

test_reviews = [
    'This product is amazing! Best purchase I have ever made.',
    'Terrible quality. Broke after one day. Complete waste of money.',
    'The product is okay. Nothing special but gets the job done.',
    'I love this! Exceeded all my expectations. Highly recommend!',
    'Very disappointed. Does not work as described. Want a refund.'
]

print('\n' + '='*60)
print('Custom Review Predictions')
print('='*60)

for review in test_reviews:
    cleaned = preprocess_text(review)
    vectorized = tfidf.transform([cleaned])
    prediction = best_model.predict(vectorized)[0]
    print(f'Review: "{review}"')
    print(f'Sentiment: {prediction}\n')
