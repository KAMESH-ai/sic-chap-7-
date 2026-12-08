# scrape_books.py
# Crawls books.toscrape.com: listing pages -> detail pages -> data/books.csv
import os
import time
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE = "https://books.toscrape.com/catalogue/"
HEADERS = {"User-Agent": "ai-text-detection-student/1.0 (your_email@example.com)"}  # put your email
MAX_PAGES = 50                       # the site has 50 listing pages
DELAY = 1.0                          # seconds between requests, to be polite
MIN_WORDS = 15                       # skip descriptions that are too short
RATING_WORDS = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}

session = requests.Session()
session.headers.update(HEADERS)


def get_soup(url):
    """Download a page and parse its HTML."""
    r = session.get(url, timeout=30)
    r.raise_for_status()
    return BeautifulSoup(r.text, "lxml")


rows = []
for page in range(1, MAX_PAGES + 1):
    listing_url = f"{BASE}page-{page}.html"
    try:
        listing = get_soup(listing_url)
    except requests.RequestException as e:
        print(f"Skipping listing page {page}: {e}")
        continue

    for pod in listing.select("article.product_pod"):
        # Star rating is shown on the listing page, e.g. class "star-rating Three"
        rating_word = [c for c in pod.select_one("p.star-rating")["class"] if c in RATING_WORDS]
        rating = RATING_WORDS[rating_word[0]] if rating_word else None

        link = urljoin(listing_url, pod.select_one("h3 a")["href"])
        time.sleep(DELAY)
        try:
            book = get_soup(link)
        except requests.RequestException as e:
            print(f"Skipping {link}: {e}")
            continue

        # The description is the paragraph right after the "Product Description" heading
        desc_tag = book.select_one("#product_description + p")
        if desc_tag is None:
            continue                                  # some books have no description
        description = desc_tag.get_text(strip=True)
        if len(description.split()) < MIN_WORDS:
            continue

        # Breadcrumb is Home > Books > Category > Title, so the category is the third link
        crumbs = [a.get_text(strip=True) for a in book.select("ul.breadcrumb li a")]
        category = crumbs[2] if len(crumbs) >= 3 else None

        rows.append({
            "title": book.select_one("h1").get_text(strip=True),
            "category": category,
            "rating": rating,
            "text": description,
            "source_url": link,
        })

    print(f"Page {page}/{MAX_PAGES} done, {len(rows)} books so far")

df = pd.DataFrame(rows)
df = df.dropna(subset=["category", "text"])
df = df.drop_duplicates(subset=["title"])

os.makedirs("data", exist_ok=True)
df.to_csv("data/books.csv", index=False)

print(f"\nSaved {len(df)} books to data/books.csv")
print(df["category"].value_counts().head(10))
