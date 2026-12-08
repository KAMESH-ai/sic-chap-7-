# Book Category Predictor

Multi-class NLP project that predicts a book's genre across 6 clean categories using `777` usable book descriptions (`995` scraped) from [Books to Scrape](https://books.toscrape.com), covering text mining, text preprocessing, n-gram/calibration modeling, and optional Unit 4 Keras benchmarks.

## Project Structure

```text
├── app_books.py            # Streamlit UI (ready for Streamlit Community Cloud)
├── train_books.py          # Calibrated text model, 5-fold CV, and artifact export
├── scrape_books.py         # Books to Scrape crawler -> data/books.csv
├── src/
│   ├── data.py             # Genre mapping, text cleaning, dataset & TF-IDF helpers
│   └── keras_bench.py      # Optional Unit 4 Keras neural network benchmarks
├── data/                   # Scraped Books to Scrape CSV (995 books)
├── artifacts/              # Trained model, metrics, confusion matrix, error examples
├── requirements.txt        # Lightweight runtime dependencies (Streamlit Cloud)
└── requirements-train.txt  # Optional local scraping & Keras training dependencies
```

## Run App Locally or on Streamlit Community Cloud

```zsh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app_books.py
```

## Retrain the deployed classifier

The deployed model uses each book's title and description. After updating `data/books.csv`, retrain and refresh the model and evaluation reports with:

```zsh
.venv/bin/python train_books.py
```

The script reports stratified five-fold cross-validation and held-out test accuracy, then saves the refreshed artifacts.

## Scrape the source data (Local)

```zsh
.venv/bin/pip install -r requirements-train.txt
.venv/bin/python scrape_books.py
.venv/bin/python train_books.py
```
