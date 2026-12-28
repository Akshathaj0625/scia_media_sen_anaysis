# scrape_youtube.py
from googleapiclient.discovery import build
import pandas as pd, time, os

os.makedirs("data/scraped", exist_ok=True)

API_KEY = "AIzaSyBXESaSBQSS97xtmw-5OYrDVyQHIVnH9KA"   # ← paste your key
youtube  = build("youtube", "v3", developerKey=API_KEY)

# Kannada search queries — mix of topics for balanced sentiment
QUERIES = [
    "ಕನ್ನಡ ಸುದ್ದಿ",           # news
    "Karnataka politics",
    "ಕನ್ನಡ ಚಲನಚಿತ್ರ review",  # movie reviews
    "ಕನ್ನಡ ಹಾಡು",             # songs
    "Bengaluru traffic",
    "Karnataka government",
    "ಕನ್ನಡ ಧಾರಾವಾಹಿ",         # TV serials
    "Karnataka flood",
    "ಕನ್ನಡ ಕ್ರೀಡೆ",            # sports
    "Mysuru tourism",
]

def get_video_ids(query, max_results=20):
    try:
        res = youtube.search().list(
            q=query, part="id", type="video",
            relevanceLanguage="kn", maxResults=max_results
        ).execute()
        return [i["id"]["videoId"] for i in res.get("items", [])
                if i["id"]["kind"] == "youtube#video"]
    except Exception as e:
        print(f"  Search error: {e}")
        return []

def get_comments(video_id, max_comments=200):
    comments = []
    try:
        req = youtube.commentThreads().list(
            part="snippet", videoId=video_id,
            maxResults=100, textFormat="plainText",
            order="relevance"
        )
        while req and len(comments) < max_comments:
            res = req.execute()
            for item in res.get("items", []):
                snippet = item["snippet"]["topLevelComment"]["snippet"]
                comments.append({
                    "text":     snippet["textDisplay"],
                    "likes":    snippet["likeCount"],
                    "video_id": video_id,
                    "source":   "YouTube"
                })
                # Also grab replies
                reply_count = item["snippet"]["totalReplyCount"]
                if reply_count > 0:
                    try:
                        replies = youtube.comments().list(
                            part="snippet",
                            parentId=item["snippet"]["topLevelComment"]["id"],
                            maxResults=20, textFormat="plainText"
                        ).execute()
                        for r in replies.get("items", []):
                            comments.append({
                                "text":     r["snippet"]["textDisplay"],
                                "likes":    r["snippet"]["likeCount"],
                                "video_id": video_id,
                                "source":   "YouTube_reply"
                            })
                    except: pass
            req = youtube.commentThreads().list_next(req, res)
    except Exception as e:
        print(f"  Comment error on {video_id}: {e}")
    return comments

# ── Run all queries ──
all_comments = []
for query in QUERIES:
    print(f"\nSearching: '{query}'")
    video_ids = get_video_ids(query, max_results=15)
    print(f"  Found {len(video_ids)} videos")
    for vid in video_ids:
        comments = get_comments(vid, max_comments=150)
        all_comments.extend(comments)
        print(f"    Video {vid}: {len(comments)} comments (total so far: {len(all_comments)})")
        time.sleep(0.5)   # be polite to API

# ── Save ──
df = pd.DataFrame(all_comments)
df = df.drop_duplicates(subset="text")
df.to_csv("data/scraped/youtube_comments.csv", index=False, encoding="utf-8-sig")
print(f"\n✓ Saved {len(df)} YouTube comments → data/scraped/youtube_comments.csv")