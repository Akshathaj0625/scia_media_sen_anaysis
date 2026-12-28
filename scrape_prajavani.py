# scrape_prajavani.py
import ssl
ssl._create_default_https_context = ssl._create_unverified_context  # fixes SSL

import requests
from bs4 import BeautifulSoup
import pandas as pd
import time, os

os.makedirs("data/scraped", exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

CATEGORIES = [
    "https://www.prajavani.net/karnataka-news",
    "https://www.prajavani.net/politics",
    "https://www.prajavani.net/entertainment-news",
    "https://www.prajavani.net/sports",
    "https://www.prajavani.net/technology",
    "https://www.prajavani.net/business",
]

def get_links(url):
    links = set()
    try:
        soup = BeautifulSoup(requests.get(url, headers=HEADERS, timeout=15).content, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "prajavani.net" in href and len(href) > 45:
                links.add(href)
            elif href.startswith("/") and len(href) > 20:
                links.add("https://www.prajavani.net" + href)
    except Exception as e:
        print(f"  Link error: {e}")
    return list(links)[:25]

def scrape_article(url):
    rows = []
    try:
        soup = BeautifulSoup(requests.get(url, headers=HEADERS, timeout=15).content, "html.parser")
        h1   = soup.find("h1")
        if h1 and len(h1.get_text(strip=True)) > 10:
            rows.append({"text": h1.get_text(strip=True), "source": "Prajavani"})
        for p in soup.find_all("p"):
            text = p.get_text(strip=True)
            if len(text) > 40:
                rows.append({"text": text, "source": "Prajavani"})
    except Exception as e:
        print(f"  Error: {e}")
    return rows

all_rows = []
print("=" * 50)
print("Scraping Prajavani Kannada News")
print("=" * 50)

for cat in CATEGORIES:
    print(f"\nCategory: {cat.split('/')[-1]}")
    links = get_links(cat)
    print(f"  Found {len(links)} links")
    for link in links:
        all_rows.extend(scrape_article(link))
        time.sleep(1.5)
    print(f"  Total rows so far: {len(all_rows)}")

df = pd.DataFrame(all_rows).drop_duplicates(subset="text")
df = df[df["text"].str.len() > 20]
df["label"] = ""
df.to_csv("data/scraped/prajavani_news.csv", index=False, encoding="utf-8-sig")
print(f"\n✓ Saved {len(df)} rows → data/scraped/prajavani_news.csv")