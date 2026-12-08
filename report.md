# Book Category Prediction from Title & Product Descriptions

## 1. Introduction

This project addresses multi-class text classification: predicting a book's genre from its title and product description. It integrates all four course units—**Text Mining** (web scraping, Bag-of-Words, TF-IDF), **Text Preprocessing** (mojibake repair, citation/artifact stripping, tokenization, stop-word removal, sequence padding), **Language Models & Calibration** (word/character n-grams and isotonic probability calibration), and **NLP with Keras** (`Tokenizer`, `pad_sequences`, `Embedding`, `GlobalAveragePooling1D`, and a TF-IDF + Sequence neural network)—while deploying a **`9.0 MB`** model on Streamlit Community Cloud.

## 2. Dataset

- **Source:** [Books to Scrape](https://books.toscrape.com) (scraped December 7, 2026).
- **Raw dataset (`data/books.csv`):** `995` unique book entries across 50 listing pages, meeting the 600–1,400 entry requirement.
- **Cleaning & 6-Genre Grouping (`777` usable books):**
  - Removed non-genre placeholders (`Default`: 151, `Add a comment`: 67), repaired UTF-8 mojibake (`Ã´` → `ô`), stripped citation brackets (`[1]`) and trailing `...more` text, and combined `title + text` via `make_model_text`.
  - Mapped all 48 real catalog categories into **6 distinct, non-overlapping genres**:
    - `Nonfiction` (`254`), `Fiction & Literature` (`196`, including Classics, Historical Fiction, Poetry, Childrens), `YA, Romance & Fantasy` (`160`), `Sequential Art` (`75`), `Mystery & Thriller` (`62`), `Food and Drink` (`30`).

## 3. Method

1. **Train/test split (`train_books.py`):** An 80/20 stratified split (`random_state=42`) divided the `777` books into **621 training** and **156 held-out test** examples.
2. **Six models compared on 5-fold stratified CV (`X_train` only):**
   - **Naive Bayes (Unit 1):** `CountVectorizer` (1–2 n-grams, English stop words, `min_df=2`) + `MultinomialNB`.
   - **Calibrated LR (`Word+Char` TF-IDF):** `LogisticRegression(C=1.5, class_weight="balanced")` with `CalibratedClassifierCV(method="isotonic", cv=3)`.
   - **Calibrated LinearSVC (`Word+Char` TF-IDF):** `LinearSVC(C=0.5, class_weight="balanced")` with `CalibratedClassifierCV(method="isotonic", cv=3)`.
   - **Sklearn Ensemble (`LR + LinearSVC + ComplementNB`):** Soft-voting ensemble combining isotonic-calibrated Logistic Regression, LinearSVC, and ComplementNB.
   - **Keras Seq Embedding + GAP (Unit 4):** Keras `Tokenizer` + `pad_sequences(160)` → `Embedding(64)` → `SpatialDropout1D(0.3)` → `GlobalAveragePooling1D` → `Dense(64)` → `Dropout(0.4)` → `Dense(6, softmax)`.
   - **Keras TF-IDF + Seq NN (Unit 4):** Keras Functional API combining the Keras `Sequence Embedding` branch with a `Word+Char TF-IDF` `Dense(64)` branch (`L2=1e-3`, `Dropout=0.4`, `EarlyStopping`).

## 4. Results

### Model Comparison (6 Clean Genres, Title + Text, 621 Train / 156 Held-Out Test)

| Model | CV Accuracy (mean ± std) | CV Macro-F1 (mean ± std) | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline (`Nonfiction`) | — | — | 0.3269 | — | — |
| Keras Seq Embedding + GAP (Unit 4) | 0.5475 ± 0.0240 | 0.4115 ± 0.0472 | 0.5513 | 0.3420 | 0.5090 |
| Keras TF-IDF + Seq NN (Unit 4) | 0.7038 ± 0.0211 | 0.6525 ± 0.0363 | 0.6859 | 0.6327 | 0.6709 |
| Naive Bayes (word counts) | 0.7150 ± 0.0062 | 0.6998 ± 0.0365 | 0.7115 | 0.6956 | 0.7043 |
| Sklearn Ensemble (`LR + LinearSVC + ComplementNB`) | 0.7215 ± 0.0372 | 0.7271 ± 0.0410 | **0.7628** | **0.7919** | **0.7601** |
| Calibrated LinearSVC (`Word+Char TF-IDF`) | 0.7295 ± 0.0266 | 0.7370 ± 0.0380 | 0.7564 | 0.7794 | 0.7548 |
| **Calibrated LR (`Word+Char TF-IDF`)** | **0.7376 ± 0.0384** | **0.7439 ± 0.0486** | **0.7564** | 0.7881 | 0.7499 |

- **Selected for Streamlit Community Cloud (best CV Macro-F1):** `Calibrated LR (Word+Char TF-IDF)` achieved **`0.7376 ± 0.0384`** CV accuracy and **`0.7439 ± 0.0486`** CV Macro-F1, reaching **`0.7564` test accuracy** (**+43.0 points** above the `0.3269` majority baseline) and **`0.7881` test Macro-F1** in a **`9.0 MB`** artifact (`best_model.pkl`).
- **Test probability statistics (`Calibrated LR`):** Mean top-1 probability = **0.695** (median **0.730**), **84.0%** of test predictions exceed 50%, and mean top-2 margin = **0.483**.

### Confusion Matrix (`Calibrated LR`, 156-Book Test Set)

| True \ Pred | Fiction & Literature | Food and Drink | Mystery & Thriller | Nonfiction | Sequential Art | YA, Romance & Fantasy |
|---|---:|---:|---:|---:|---:|---:|
| **Fiction & Literature** | 19 | 0 | 4 | 11 | 1 | 4 |
| **Food and Drink** | 0 | 6 | 0 | 0 | 0 | 0 |
| **Mystery & Thriller** | 2 | 0 | 10 | 1 | 0 | 0 |
| **Nonfiction** | 3 | 0 | 2 | 46 | 0 | 0 |
| **Sequential Art** | 0 | 0 | 0 | 1 | 14 | 0 |
| **YA, Romance & Fantasy** | 7 | 0 | 1 | 0 | 1 | 23 |

### Per-Category Classification Report (`Calibrated LR`, 156-Book Test Set)

```text
                       precision    recall  f1-score   support

 Fiction & Literature       0.61      0.49      0.54        39
       Food and Drink       1.00      1.00      1.00         6
   Mystery & Thriller       0.59      0.77      0.67        13
           Nonfiction       0.78      0.90      0.84        51
       Sequential Art       0.88      0.93      0.90        15
YA, Romance & Fantasy       0.85      0.72      0.78        32

             accuracy                           0.76       156
            macro avg       0.78      0.80      0.79       156
         weighted avg       0.75      0.76      0.75       156
```

## 5. App Uncertainty Warning

In [app_books.py](file:///Users/kamesh/Projects%201st/sic%20mini%20/app_books.py), predictions with a top-2 probability margin below **10%** trigger a yellow `st.warning` banner. Verified via Streamlit `AppTest` and live server health check on `http://localhost:8501`.

## 6. Discussion

- **Combining `title + text` with 6 distinct genres & isotonic calibration:** Moving to 6 clean genres with isotonic calibration and including the book title lifted 5-fold CV accuracy to **`0.7376 ± 0.0384`** (`0.7439` CV Macro-F1) and pushed **84.0%** of test predictions above 50% (`0.695` mean confidence, `0.730` median), with `Food and Drink` at `1.00` F1, `Sequential Art` at `0.90` F1, and `Nonfiction` at `0.84` F1.
- **Why `Calibrated LR` beat Keras & Naive Bayes:** On `621` training examples, `Keras Seq Embedding` (`0.5475` CV accuracy) and `Keras TF-IDF + Seq NN` (`0.7038` CV accuracy) had lower CV Macro-F1 than regularized `Calibrated LR` (`0.7376` CV accuracy, `0.7439` Macro-F1), while producing a single `9.0 MB` artifact suited for Streamlit Community Cloud.

## 7. Limitations

- **Broader genre labels:** Combining 48 catalog tags into 6 broader genres trades sub-genre specificity (`Poetry` vs. `Historical Fiction`) for reliable accuracy and well-calibrated probabilities.
- **Practice catalog:** Books to Scrape is a synthetic sandbox site, so performance may vary on commercial bookstore blurbs.

## 8. Conclusion

Grouping all 777 usable `books.toscrape.com` books into **6 clean genres** using **`title + text`** and an **isotonic-calibrated `Word+Char` TF-IDF Logistic Regression** achieved **`0.7376 ± 0.0384` CV accuracy**, **`0.7564` held-out test accuracy** (**+43.0 points** above majority baseline), **`0.7881` Macro-F1**, **84.0%** predictions above 50% confidence, and a **`9.0 MB`** footprint ready for free Streamlit Community Cloud deployment.
