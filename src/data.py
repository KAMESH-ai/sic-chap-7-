# Shared data loading, text cleaning, and feature extraction utilities.
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

BOOKS_SCRAPE = "data/books.csv"
EXCLUDE_CATEGORIES = {"Default", "Add a comment"}

# Map all 48 real catalog categories into 6 clean, distinct genres (777 books total)
GENRE_MAP = {
    # Nonfiction (254)
    "Nonfiction": "Nonfiction", "History": "Nonfiction", "Science": "Nonfiction",
    "Music": "Nonfiction", "Business": "Nonfiction", "Travel": "Nonfiction",
    "Philosophy": "Nonfiction", "Autobiography": "Nonfiction", "Art": "Nonfiction",
    "Religion": "Nonfiction", "Psychology": "Nonfiction", "Spirituality": "Nonfiction",
    "Self Help": "Nonfiction", "Biography": "Nonfiction", "Sports and Games": "Nonfiction",
    "Politics": "Nonfiction", "Health": "Nonfiction", "Christian": "Nonfiction",
    "Historical": "Nonfiction", "Cultural": "Nonfiction", "Academic": "Nonfiction",
    "Parenting": "Nonfiction",
    # Fiction & Literature (196, including Childrens & Classics)
    "Fiction": "Fiction & Literature", "Historical Fiction": "Fiction & Literature",
    "Poetry": "Fiction & Literature", "Classics": "Fiction & Literature",
    "Womens Fiction": "Fiction & Literature", "Humor": "Fiction & Literature",
    "Christian Fiction": "Fiction & Literature", "Contemporary": "Fiction & Literature",
    "Novels": "Fiction & Literature", "Short Stories": "Fiction & Literature",
    "Adult Fiction": "Fiction & Literature", "Childrens": "Fiction & Literature",
    # YA, Romance & Fantasy (160)
    "Young Adult": "YA, Romance & Fantasy", "Romance": "YA, Romance & Fantasy",
    "New Adult": "YA, Romance & Fantasy", "Erotica": "YA, Romance & Fantasy",
    "Fantasy": "YA, Romance & Fantasy", "Science Fiction": "YA, Romance & Fantasy",
    "Paranormal": "YA, Romance & Fantasy",
    # Mystery & Thriller (62)
    "Mystery": "Mystery & Thriller", "Horror": "Mystery & Thriller",
    "Thriller": "Mystery & Thriller", "Crime": "Mystery & Thriller",
    "Suspense": "Mystery & Thriller",
    # Standalone distinct categories
    "Sequential Art": "Sequential Art",   # 75
    "Food and Drink": "Food and Drink",   # 30
}


def clean_text(text):
    """Repair UTF-8 mojibake and strip trailing '...more' / citation artifacts."""
    try:
        text = text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    text = re.sub(r"\[\d+\]", " ", text)
    text = re.sub(r"\.\.\.\s*more$", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def make_model_text(title, text):
    """Combine optional book title and description into one cleaned input string."""
    clean_title = clean_text(str(title or ""))
    clean_desc = clean_text(str(text or ""))
    return f"{clean_title}. {clean_desc}" if clean_title else clean_desc


def make_tfidf_union():
    """Combined word (1-2) and character (2-5) TF-IDF feature union."""
    return FeatureUnion([
        ("word", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
    ])


def load_books_dataset(scrape_path=BOOKS_SCRAPE):
    """Load, clean, map to 6 coherent genres, and deduplicate book entries."""
    df = pd.read_csv(scrape_path).dropna(subset=["text", "category"]).copy()
    df["title"] = df["title"].fillna("").map(clean_text)
    df["text"] = df["text"].map(clean_text)
    df = df[~df["category"].isin(EXCLUDE_CATEGORIES)].copy()
    df["label"] = df["category"].map(GENRE_MAP)
    if df["label"].isna().any():
        missing = df.loc[df["label"].isna(), "category"].unique().tolist()
        raise ValueError(f"Unmapped categories found: {missing}")

    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)
    model_texts = np.array(
        [make_model_text(t, d) for t, d in zip(df["title"], df["text"])],
        dtype=object,
    )
    labels = sorted(df["label"].unique())
    label_to_id = {name: idx for idx, name in enumerate(labels)}
    y = np.array([label_to_id[name] for name in df["label"].to_numpy(dtype=object)])
    return df, model_texts, y, labels
