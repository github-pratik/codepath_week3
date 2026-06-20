#!/usr/bin/env python3
import json
import os
import re
import time
import urllib.request
import urllib.error
import pandas as pd

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(_PROJECT_ROOT, "data", "raw_scraped.csv")
UA = "Mozilla/5.0 TakeMeter/1.0"

ENDPOINTS = [
    ("https://www.reddit.com/r/LetsTalkMusic/top.json?t=year&limit=100", "LetsTalkMusic"),
    ("https://www.reddit.com/r/indieheads/top.json?t=year&limit=100", "indieheads"),
    ("https://www.reddit.com/r/LetsTalkMusic/comments.json?limit=100", "LetsTalkMusic"),
    ("https://www.reddit.com/r/indieheads/comments.json?limit=100", "indieheads"),
]

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MD_RE = re.compile(r"[*_`>#~\[\]()]|&amp;|&gt;|&lt;|&#\d+;")
WS_RE = re.compile(r"\s+")
BAD = {"[deleted]", "[removed]", ""}


def clean(t):
    if not t:
        return ""
    t = URL_RE.sub("", t)
    t = t.replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")
    t = MD_RE.sub("", t)
    t = WS_RE.sub(" ", t).strip()
    return t


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def extract(data):
    out = []
    children = data.get("data", {}).get("children", [])
    for c in children:
        d = c.get("data", {})
        for field in ("selftext", "body"):
            txt = d.get(field)
            if txt:
                out.append(txt)
    return out


def main():
    errors = []
    rows = []
    seen = set()
    for url, sub in ENDPOINTS:
        try:
            data = fetch(url)
            texts = extract(data)
            for raw in texts:
                t = clean(raw)
                if t.lower() in BAD:
                    continue
                if not (40 <= len(t) <= 600):
                    continue
                key = t.lower()
                if key in seen:
                    continue
                seen.add(key)
                rows.append({"text": t, "source": sub})
        except urllib.error.HTTPError as e:
            errors.append(f"{url} -> HTTP {e.code}")
        except Exception as e:
            errors.append(f"{url} -> {type(e).__name__}: {e}")
        time.sleep(2)

    df = pd.DataFrame(rows, columns=["text", "source"])
    df.to_csv(OUT, index=False)
    print(f"ROWS={len(df)}")
    if errors:
        print("ERRORS=" + " | ".join(errors))


if __name__ == "__main__":
    main()
