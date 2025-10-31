"""
Pipeline: OpenAI (LinkedIn/X/Instagram) → YouTube → Combine
-----------------------------------------------------------
- Uses OpenAI to discover individual AI influencers from LinkedIn, X, Instagram.
- Uses YouTube Data API to fetch just enough AI creators to reach TARGET_TOTAL.
- Deduplicates by Name + Link (case-insensitive).
- Saves:
    data/raw/openai_influencers.csv
    data/raw/youtube_influencers.csv
    data/processed/influencers_combined.csv

Env (.env):
  OPENAI_API_KEY=sk-...
  YOUTUBE_API_KEY=AIza...
  TARGET_TOTAL=60    # optional (default 60)
"""

import os
import json
import math
from pathlib import Path
from typing import List, Dict, Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# -----------------------------
# Setup
# -----------------------------
load_dotenv()
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
TARGET_TOTAL = int(os.getenv("TARGET_TOTAL", "60"))

if not OPENAI_KEY:
    raise ValueError("❌ OPENAI_API_KEY missing in .env")
if not YOUTUBE_API_KEY:
    raise ValueError("❌ YOUTUBE_API_KEY missing in .env")

client = OpenAI(api_key=OPENAI_KEY)

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

RAW_OAI = RAW_DIR / "openai_influencers.csv"
RAW_YT = RAW_DIR / "youtube_influencers.csv"
OUT_FILE = PROC_DIR / "influencers_combined.csv"

WANTED_COLS = ["Name","Platform","Followers","Niche","Engagement Rate","Link","Source"]

# -----------------------------
# Helpers
# -----------------------------
def ensure_unique_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()].copy()
    return df

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_unique_columns(df)
    rename_auto = {c: c.title().replace("_", " ") for c in df.columns}
    df = df.rename(columns=rename_auto)
    for col in WANTED_COLS:
        if col not in df.columns:
            df[col] = ""
    return ensure_unique_columns(df)[WANTED_COLS]

def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["__name_lower"] = df["Name"].fillna("").astype(str).str.lower().str.strip()
    df["__link_lower"] = df["Link"].fillna("").astype(str).str.lower().str.strip()
    df = df.drop_duplicates(subset=["__link_lower"])
    df = df.drop_duplicates(subset=["__name_lower"])
    return df.drop(columns=["__name_lower","__link_lower"]).reset_index(drop=True)

def likely_company(name) -> bool:
    if not isinstance(name, str):
        return False
    bad = ["Labs", "Inc", "Corp", "Research", "Technologies", "Company", "Studio", "Foundation"]
    return any(b.lower() in name.lower() for b in bad)

def abbreviate(n) -> str:
    try:
        n = int(n)
    except Exception:
        return "N/A"
    if n < 1000:
        return str(n)
    units = ["", "K", "M", "B", "T"]
    k = 0
    num = float(n)
    while num >= 1000 and k < len(units)-1:
        num /= 1000.0
        k += 1
    s = f"{num:.1f}".rstrip("0").rstrip(".")
    return f"{s}{units[k]}"

def parse_abbrev(x: str) -> float:
    """Convert abbreviated string (e.g., '1.5M') back to numeric value for sorting."""
    if not isinstance(x, str): return -1.0
    if x in ("Hidden","N/A",""): return -1.0
    try:
        if x.endswith("K"): return float(x[:-1]) * 1_000
        if x.endswith("M"): return float(x[:-1]) * 1_000_000
        if x.endswith("B"): return float(x[:-1]) * 1_000_000_000
        return float(x)
    except Exception:
        return -1.0

# -----------------------------
# OpenAI discovery (LNKD/X/IG)
# -----------------------------
TRUSTED_SOURCES = """
Reference public lists (e.g., LinkedIn Top Voices in AI, HubSpot AI influencers, Notion AI creators).
Prefer real individual creators; exclude companies/organizations/teams.
"""

QUERIES = [
    f"{TRUSTED_SOURCES}\n"
    "Return JSON object {'influencers':[...]} with 25 real individual AI influencers "
    "on LinkedIn or X (Twitter) in 2025. EXACT keys per item: "
    "{name, platform, followers, niche, engagement, link, source}. No companies. JSON only.",

    f"{TRUSTED_SOURCES}\n"
    "Return JSON object {'influencers':[...]} with 25 real individual AI creators "
    "on Instagram in 2025. EXACT keys per item: "
    "{name, platform, followers, niche, engagement, link, source}. No companies. JSON only."
]

def ask_openai(prompt: str) -> List[Dict[str, Any]]:
    try:
        r = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.5,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system",
                 "content": "Always return a JSON object {'influencers': [...]} with the exact fields requested."},
                {"role": "user", "content": prompt},
            ],
        )
        data = json.loads(r.choices[0].message.content)
        return data.get("influencers", [])
    except Exception as e:
        print(f"⚠️ OpenAI query failed: {e}")
        return []

def normalize_openai_rows(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=WANTED_COLS)
    df = pd.DataFrame(rows)
    rename = {
        "name":"Name",
        "platform":"Platform",
        "followers":"Followers",
        "niche":"Niche",
        "engagement":"Engagement Rate",
        "link":"Link",
        "source":"Source",
    }
    df = df.rename(columns=rename)
    for col in WANTED_COLS:
        if col not in df.columns:
            df[col] = ""
    df["Platform"] = df["Platform"].astype(str)
    df = df[df["Platform"].str.lower().isin(["linkedin","x","twitter","instagram"])]
    df["Platform"] = df["Platform"].str.replace("twitter","X", case=False)
    df["Platform"] = df["Platform"].str.replace("x","X", case=False)

    df["Name"] = df["Name"].fillna("").astype(str).str.strip()
    df["Link"] = df["Link"].fillna("").astype(str).str.strip()
    df = df[~df["Name"].apply(likely_company)]
    df = df.drop_duplicates(subset=["Name"]).drop_duplicates(subset=["Link"])
    return normalize_columns(df)

def run_openai_phase() -> pd.DataFrame:
    print("🔎 OpenAI: discovering LinkedIn / X / Instagram influencers…")
    rows: List[Dict[str, Any]] = []
    for q in QUERIES:
        batch = ask_openai(q)
        print(f"   → {len(batch)} items")
        rows.extend(batch)

    if len(rows) < 40:
        print("⚠️ Fewer than 40 discovered — expanding…")
        extra = ask_openai(
            f"{TRUSTED_SOURCES}\n"
            "Return JSON object {'influencers':[...]} with 25 additional individual AI influencers "
            "across LinkedIn, X, or Instagram in 2025. EXACT keys: "
            "{name, platform, followers, niche, engagement, link, source}. No companies. JSON only."
        )
        print(f"   → expansion: {len(extra)} items")
        rows.extend(extra)

    df = normalize_openai_rows(rows)
    df.to_csv(RAW_OAI, index=False, encoding="utf-8")
    print(f"💾 Saved OpenAI raw → {RAW_OAI.resolve()}  (rows: {len(df)})")
    return df

# -----------------------------
# YouTube phase (top-up to TARGET_TOTAL)
# -----------------------------
YT_TERMS = ["AI tools", "machine learning", "generative AI", "AI education", "AI tutorial"]

def fetch_youtube_candidates(needed: int) -> pd.DataFrame:
    """Fetch ~2x needed candidates, sort by subscribers, return top."""
    if needed <= 0:
        return pd.DataFrame(columns=WANTED_COLS)

    youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
    per_query = max(5, math.ceil((needed * 2) / len(YT_TERMS)))
    channels, channel_ids = [], []

    try:
        for term in YT_TERMS:
            req = youtube.search().list(
                q=term, part="snippet", type="channel", maxResults=min(per_query, 50)
            )
            res = req.execute()
            for item in res.get("items", []):
                cid = item["snippet"]["channelId"]
                title = item["snippet"]["channelTitle"]
                channels.append((cid, title, term))
                channel_ids.append(cid)

        stats = {}
        for i in range(0, len(channel_ids), 50):
            batch = channel_ids[i:i+50]
            sreq = youtube.channels().list(part="statistics", id=",".join(batch))
            sres = sreq.execute()
            for ch in sres.get("items", []):
                cid = ch["id"]
                subs = ch.get("statistics", {}).get("subscriberCount")
                stats[cid] = "Hidden" if subs is None else abbreviate(subs)

        rows = []
        for cid, title, term in channels:
            followers = stats.get(cid, "N/A")
            rows.append({
                "Name": title,
                "Platform": "YouTube",
                "Followers": followers,
                "Niche": term.title(),
                "Engagement Rate": "Unknown",
                "Link": f"https://www.youtube.com/channel/{cid}",
                "Source": "YouTube API",
                "__score": parse_abbrev(followers),
            })

        df = pd.DataFrame(rows)
        if df.empty:
            return df

        df = df.sort_values("__score", ascending=False).drop(columns="__score", errors="ignore")
        df = df.drop_duplicates(subset=["Link"]).reset_index(drop=True)
        df = df.head(needed)
        return normalize_columns(df)

    except HttpError as e:
        print(f"❌ YouTube API error: {e}")
        return pd.DataFrame(columns=WANTED_COLS)

# -----------------------------
# Main
# -----------------------------
def main():
    df_oai = run_openai_phase()

    remaining = max(0, TARGET_TOTAL - len(df_oai))
    print(f"🎯 Target total = {TARGET_TOTAL}. Need from YouTube = {remaining}")

    if remaining > 0:
        print("🎥 YouTube: fetching just enough top channels…")
        df_yt = fetch_youtube_candidates(remaining)
        df_yt.to_csv(RAW_YT, index=False, encoding="utf-8")
        print(f"💾 Saved YouTube raw → {RAW_YT.resolve()}  (rows: {len(df_yt)})")
    else:
        df_yt = pd.DataFrame(columns=WANTED_COLS)

    combined = pd.concat([df_oai, df_yt], ignore_index=True, sort=False)
    combined = normalize_columns(combined)
    combined = dedupe(combined)
    combined = combined[~combined["Name"].apply(likely_company)].reset_index(drop=True)

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUT_FILE, index=False, encoding="utf-8")

    print(f"✅ Final combined saved → {OUT_FILE.resolve()}  (rows: {len(combined)})")
    print("\n📊 Preview:\n", combined.head(5))

if __name__ == "__main__":
    main()
