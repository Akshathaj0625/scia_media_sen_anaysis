# scrape_reddit.py
import requests
import pandas as pd
import time
import os
import ssl
import certifi

os.makedirs("data/scraped", exist_ok=True)

# Fix SSL on Windows
os.environ["SSL_CERT_FILE"] = certifi.where()

HEADERS = {"User-Agent": "KannadaResearch/1.0 (student project)"}

# Reddit JSON API — completely free, no login needed
SUBREDDITS = ["Karnataka", "bangalore", "india", "Kannada"]
SEARCH_TERMS = ["Kannada", "Karnataka", "ಕನ್ನಡ", "Bengaluru", "Bengaluru traffic",
                "Karnataka government", "Kannada movie"]

all_posts = []

def scrape_subreddit(subreddit, limit=100):
    rows = []
    for sort in ["hot", "top", "new"]:
        url = f"https://www.reddit.com/r/{subreddit}/{sort}.json?limit=100"
        try:
            res  = requests.get(url, headers=HEADERS, timeout=15,
                                verify=certifi.where())
            data = res.json()
            for post in data["data"]["children"]:
                p = post["data"]
                # Post title + body
                text = p["title"] + " " + p.get("selftext", "")
                if len(text.strip()) > 10:
                    rows.append({"text": text.strip(),
                                 "score": p["score"],
                                 "source": f"Reddit_r/{subreddit}"})
            print(f"  r/{subreddit} [{sort}]: {len(data['data']['children'])} posts")
            time.sleep(2)
        except Exception as e:
            print(f"  Error r/{subreddit}/{sort}: {e}")
    return rows

def search_reddit(term, limit=100):
    rows = []
    url  = f"https://www.reddit.com/search.json?q={requests.utils.quote(term)}&limit=100&sort=relevance"
    try:
        res  = requests.get(url, headers=HEADERS, timeout=15,
                            verify=certifi.where())
        data = res.json()
        for post in data["data"]["children"]:
            p    = post["data"]
            text = p["title"] + " " + p.get("selftext", "")
            if len(text.strip()) > 10:
                rows.append({"text": text.strip(),
                             "score": p["score"],
                             "source": "Reddit_search"})
        print(f"  Search '{term}': {len(rows)} posts")
        time.sleep(2)
    except Exception as e:
        print(f"  Search error '{term}': {e}")
    return rows

print("=" * 50)
print("Scraping Reddit for Kannada content")
print("=" * 50)

for sub in SUBREDDITS:
    print(f"\nScraping r/{sub}...")
    all_posts.extend(scrape_subreddit(sub))

for term in SEARCH_TERMS:
    print(f"\nSearching: '{term}'")
    all_posts.extend(search_reddit(term))

df = pd.DataFrame(all_posts)
df = df.drop_duplicates(subset="text")
df = df[df["text"].str.strip().str.len() > 15]
df.to_csv("data/scraped/reddit_posts.csv", index=False, encoding="utf-8-sig")
print(f"\n✓ Saved {len(df)} Reddit posts → data/scraped/reddit_posts.csv")