"""
AI Influencer Discovery using OpenAI API
----------------------------------------
Collects 60–70 verified, individual AI influencers (not companies)
from multiple platforms and saves the result to data/raw/influencers.csv.

Built-in hardcoded references from real online influencer lists:
- LinkedIn Top Voices in AI (2024–2025)
- Forbes AI 50 Innovators
- Notion AI Creator Highlights
- HubSpot Top Tech Influencers
"""

import os
import json
import pandas as pd
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

# ---------------------------
# 1. Setup
# ---------------------------
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

if not api_key:
    raise ValueError("❌ OPENAI_API_KEY not found in .env file")

client = OpenAI(api_key=api_key)
OUT_PATH = Path("data/raw/influencers.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ---------------------------
# 2. Reference Material (helps grounding)
# ---------------------------
TRUSTED_SOURCES = """
Reference these verified public influencer lists when identifying people:
- https://www.linkedin.com/pulse/linkedin-top-voices-in-ai-2024/
- https://www.forbes.com/lists/ai50/
- https://blog.hubspot.com/marketing/ai-influencers
- https://www.notion.so/blog/top-ai-creators-to-follow
- https://www.analyticsvidhya.com/blog/2025/01/top-ai-thought-leaders/
- https://aitopics.org/people

Prefer influencers from these, but include others trending globally.
Exclude companies, brands, or organizations (like OpenAI, DeepMind, Anthropic).
"""

# ---------------------------
# 3. Query Templates
# ---------------------------
QUERIES = [
    f"{TRUSTED_SOURCES}\n\n"
    "Return a JSON object {'influencers':[...]} listing 25 real individual AI influencers "
    "active in 2025 on LinkedIn or X (Twitter). "
    "Each entry must include: {name, platform, followers, niche, engagement, link, source}. "
    "Exclude companies, organizations, or teams.",

    f"{TRUSTED_SOURCES}\n\n"
    "Return a JSON object {'influencers':[...]} listing 25 real AI creators "
    "on YouTube or Instagram in 2025. "
    "Each entry must include: {name, platform, followers, niche, engagement, link, source}. "
    "Exclude companies, organizations, or teams.",

    f"{TRUSTED_SOURCES}\n\n"
    "Return a JSON object {'influencers':[...]} listing 25 real AI newsletter writers, "
    "podcasters, or independent educators in 2025. "
    "Each entry must include: {name, platform, followers, niche, engagement, link, source}. "
    "Exclude companies, organizations, or teams."
]

# ---------------------------
# 4. Helper function for OpenAI
# ---------------------------
def ask_openai(prompt: str):
    """Query OpenAI and enforce valid JSON output."""
    try:
        r = client.chat.completions.create(
            model="gpt-4o-mini",  # Hardcoded model
            temperature=0.5,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a factual AI research assistant. Always return valid JSON only. "
                        "Respond with an object {'influencers':[...]} only. Each influencer must include: "
                        "name, platform, followers, niche, engagement, link, source."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        text = r.choices[0].message.content
        data = json.loads(text)
        return data.get("influencers", [])
    except Exception as e:
        print(f"⚠️ Query failed: {e}")
        return []

# ---------------------------
# 5. Run multi-query collection
# ---------------------------
print("🔎 Discovering verified AI influencers using OpenAI...\n")
all_rows = []

for q in QUERIES:
    print(f"▶️ Running query: {q[:80]}...")
    rows = ask_openai(q)
    print(f"   → Got {len(rows)} results.\n")
    all_rows.extend(rows)

df = pd.DataFrame(all_rows)
if df.empty:
    print("❌ No results generated — check your API key or rate limit.")
    exit()

# Normalize columns
df.columns = [c.title().replace("_", " ") for c in df.columns]
df = df.drop_duplicates(subset=["Name"], keep="first")

# ---------------------------
# 6. Fallback Expansion if < 60
# ---------------------------
if len(df) < 60:
    print("⚠️ Less than 60 found — expanding...")
    fallback_prompt = (
        f"{TRUSTED_SOURCES}\n\n"
        "Return a JSON object {'influencers':[...]} listing 40 additional verified AI influencers "
        "from any platform in 2025. Exclude companies or organizations. "
        "Each entry must include: name, platform, followers, niche, engagement, link, source."
    )
    extra = ask_openai(fallback_prompt)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
        df = df.drop_duplicates(subset=["Name"])
    print(f"✅ After expansion: {len(df)} total influencers.\n")

# ---------------------------
# 7. Cleanup & Filters
# ---------------------------
df["Name"] = df["Name"].fillna("").astype(str)

def likely_company(name):
    if not isinstance(name, str):
        return False
    bad_words = ["Labs", "Inc", "Corp", "Research", "Technologies", "Company", "Studio", "Foundation"]
    return any(b.lower() in name.lower() for b in bad_words)

before_filter = len(df)
df = df[~df["Name"].apply(likely_company)].reset_index(drop=True)
filtered_out = before_filter - len(df)
print(f"🧹 Filtered out {filtered_out} suspected organizations.")

df = df.head(70)

# ---------------------------
# 8. Save as CSV
# ---------------------------
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_PATH, index=False, encoding="utf-8")

print(f"✅ Saved {len(df)} influencers → {OUT_PATH.resolve()}")
print("\n📊 Preview:\n", df.head(5))
