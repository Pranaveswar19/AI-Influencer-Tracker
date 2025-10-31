"""
Analyze & Visualize Influencer Dataset
--------------------------------------
Reads the combined dataset and produces:
- Summary CSVs (platform counts, niche counts, top influencers)
- Charts (PNG): platform counts, engagement distribution, niche top-10, top-15 by followers, follower distribution
- A concise Markdown "Platform Analysis Report"

Inputs (first existing is used):
  - data/processed/influencers_combined.csv
  - data/raw/influencers.csv
  - data/raw/openai_influencers.csv  +  data/raw/youtube_influencers.csv (merged on the fly if needed)

Outputs:
  - data/figures/platform_counts.png
  - data/figures/engagement_distribution.png
  - data/figures/niche_top10.png
  - data/figures/top15_by_followers.png
  - data/figures/followers_distribution_by_platform.png
  - data/processed/platform_counts.csv
  - data/processed/niche_counts.csv
  - data/processed/top_influencers.csv
  - data/processed/platform_analysis_report.md
"""

import os
from pathlib import Path
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# Paths
# ----------------------------
PROC_DIR = Path("data/processed")
RAW_DIR  = Path("data/raw")
FIG_DIR  = Path("data/figures")
PROC_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES = [
    PROC_DIR / "influencers_combined.csv",
    RAW_DIR  / "influencers.csv",
]

RAW_FALLBACKS = [
    RAW_DIR / "openai_influencers.csv",
    RAW_DIR / "youtube_influencers.csv",
]

# Final canonical schema (no "Content Type")
WANTED_COLS = ["Name","Platform","Followers","Niche","Engagement Rate","Link","Source"]

# ----------------------------
# Helpers
# ----------------------------
def load_dataset() -> pd.DataFrame:
    for p in CANDIDATES:
        if p.exists():
            df = pd.read_csv(p)
            print(f"📦 Loaded dataset → {p} ({len(df)} rows)")
            return df

    # fallback: merge raw OAI + YT if present
    frames = []
    for p in RAW_FALLBACKS:
        if p.exists():
            frames.append(pd.read_csv(p))
            print(f"📦 Loaded partial raw → {p}")
    if frames:
        df = pd.concat(frames, ignore_index=True, sort=False)
        print(f"🔁 Merged partial raw files ({len(df)} rows)")
        return df

    raise FileNotFoundError(
        "No dataset found. Expected one of:\n"
        f"- {CANDIDATES[0]}\n- {CANDIDATES[1]}\n"
        f"or raw fallbacks: {', '.join(str(x) for x in RAW_FALLBACKS)}"
    )

def ensure_unique_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df.loc[:, ~pd.Index(df.columns).duplicated()].copy()

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = ensure_unique_columns(df)
    # Title-case + underscore cleanup
    rename_auto = {c: str(c).title().replace("_", " ") for c in df.columns}
    df = df.rename(columns=rename_auto)
    # Map common variants
    if "Engagement" in df.columns and "Engagement Rate" not in df.columns:
        df = df.rename(columns={"Engagement":"Engagement Rate"})
    # Ensure canonical schema
    for col in WANTED_COLS:
        if col not in df.columns:
            df[col] = ""
    df = df[WANTED_COLS]
    return ensure_unique_columns(df)

def dedupe_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["__name"] = df["Name"].fillna("").astype(str).str.lower().str.strip()
    df["__link"] = df["Link"].fillna("").astype(str).str.lower().str.strip()
    df = df.drop_duplicates(subset=["__link"])
    df = df.drop_duplicates(subset=["__name"])
    return df.drop(columns=["__name","__link"]).reset_index(drop=True)

def parse_followers_to_number(s):
    """
    Convert follower strings to float numbers:
    - '1.2M' -> 1_200_000
    - '500K' -> 500_000
    - 'Hidden'/'N/A'/'' -> NaN
    """
    if not isinstance(s, str):
        return np.nan
    s = s.strip()
    if s == "" or s.lower() in ("n/a","unknown","hidden","none","null"):
        return np.nan
    # keep digits and unit
    try:
        if s[-1] in ("K","M","B","T"):
            val = float(s[:-1])
            unit = s[-1]
            mult = {"K":1e3,"M":1e6,"B":1e9,"T":1e12}[unit]
            return val * mult
        # remove commas if any
        s_clean = s.replace(",", "")
        return float(s_clean)
    except Exception:
        return np.nan

def normalize_engagement(x: str) -> str:
    if not isinstance(x, str):
        return "Unknown"
    x = x.strip().lower()
    if x.startswith("h"): return "High"
    if x.startswith("m"): return "Medium"
    if x.startswith("l"): return "Low"
    return "Unknown"

def likely_company(name) -> bool:
    if not isinstance(name, str):
        return False
    bad = [" Labs", " Inc", " Corp", " Research", " Technologies", " Company", " Studio", " Foundation"]
    # space-prefixed terms reduce false positives like "AI Explained"
    return any(b.lower() in name.lower() for b in bad)

# ----------------------------
# Visualization helpers
# ----------------------------
def save_bar(ax, out_path: Path, title: str, xlabel: str, ylabel: str):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def save_pie(ax, out_path: Path, title: str):
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def save_hist(ax, out_path: Path, title: str, xlabel: str, ylabel: str):
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

# ----------------------------
# Main analysis
# ----------------------------
def main():
    df = load_dataset()
    df = normalize_columns(df)
    df = dedupe_rows(df)

    # remove obvious orgs
    before = len(df)
    df = df[~df["Name"].apply(likely_company)].reset_index(drop=True)
    removed = before - len(df)
    print(f"🧹 Removed {removed} suspected organizations. Remaining: {len(df)}")

    # clean engagement + followers
    df["Engagement Rate"] = df["Engagement Rate"].apply(normalize_engagement)
    df["Followers Num"] = df["Followers"].apply(parse_followers_to_number)

    # --- summaries
    platform_counts = (
        df["Platform"].astype(str).str.strip().replace({"twitter":"X","x":"X","X":"X","Linkedin":"LinkedIn"})
          .value_counts(dropna=False)
          .rename_axis("Platform").reset_index(name="Count")
    )
    niche_counts = (
        df["Niche"].astype(str).str.strip().replace({"": "Unknown", "nan": "Unknown"})
          .value_counts().head(15).rename_axis("Niche").reset_index(name="Count")
    )
    engagement_counts = (
        df["Engagement Rate"].astype(str).str.strip().replace({"": "Unknown"})
          .value_counts().rename_axis("Engagement Rate").reset_index(name="Count")
    )
    # top by followers (where we have numbers)
    top_by_followers = (
        df[~df["Followers Num"].isna()]
          .sort_values("Followers Num", ascending=False)
          .head(15)[["Name","Platform","Followers","Niche","Engagement Rate","Link","Source","Followers Num"]]
    )

    # save summary CSVs
    platform_counts.to_csv(PROC_DIR / "platform_counts.csv", index=False)
    niche_counts.to_csv(PROC_DIR / "niche_counts.csv", index=False)
    top_by_followers.drop(columns=["Followers Num"]).to_csv(PROC_DIR / "top_influencers.csv", index=False)

    # --- charts
    # 1) platform counts (bar)
    plt.figure(figsize=(8,5))
    ax = platform_counts.plot(kind="bar", x="Platform", y="Count", legend=False)
    save_bar(ax, FIG_DIR / "platform_counts.png", "Influencers per Platform", "Platform", "Count")

    # 2) engagement distribution (bar/pie)
    plt.figure(figsize=(7,5))
    ax = engagement_counts.plot(kind="bar", x="Engagement Rate", y="Count", legend=False)
    save_bar(ax, FIG_DIR / "engagement_distribution.png", "Engagement Level Distribution", "Engagement", "Count")

    # 3) niche top10 (barh)
    top10_niches = niche_counts.head(10)
    plt.figure(figsize=(8,6))
    ax = top10_niches.plot(kind="barh", x="Niche", y="Count", legend=False)
    save_bar(ax, FIG_DIR / "niche_top10.png", "Top 10 Niches by Influencer Count", "Count", "Niche")

    # 4) top 15 by followers (barh)
    if not top_by_followers.empty:
        plt.figure(figsize=(9,7))
        ax = top_by_followers.iloc[::-1].plot(
            kind="barh", x="Name", y="Followers Num", legend=False
        )
        ax.set_yticklabels([f"{n} ({p})" for n,p in zip(top_by_followers.iloc[::-1]["Name"], top_by_followers.iloc[::-1]["Platform"])])
        ax.set_xticks(ax.get_xticks())
        save_bar(ax, FIG_DIR / "top15_by_followers.png", "Top 15 Influencers by Followers (numeric)", "Followers (approx.)", "")

    # 5) followers distribution by platform (boxplot) — where numeric exists
    df_follow = df.dropna(subset=["Followers Num"]).copy()
    if not df_follow.empty:
        plt.figure(figsize=(9,6))
        # create boxplot data dict
        groups = df_follow.groupby("Platform")["Followers Num"].apply(list).to_dict()
        ax = plt.gca()
        ax.boxplot(groups.values(), labels=list(groups.keys()), showfliers=False)
        save_hist(ax, FIG_DIR / "followers_distribution_by_platform.png", "Follower Distribution by Platform", "Platform", "Followers (approx.)")

    # --- quick textual insights
    total = len(df)
    plat_top = platform_counts.iloc[0].to_dict() if not platform_counts.empty else {"Platform":"N/A","Count":0}
    most_common_niche = niche_counts.iloc[0].to_dict() if not niche_counts.empty else {"Niche":"N/A","Count":0}
    eng_split = ", ".join([f"{row['Engagement Rate']}: {row['Count']}" for _, row in engagement_counts.iterrows()])

    # follower stats by platform
    follower_stats = (
        df_follow.groupby("Platform")["Followers Num"]
            .agg(["count","median","mean"])
            .sort_values("median", ascending=False)
    )

    # write markdown report
    report_path = PROC_DIR / "platform_analysis_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Platform Analysis Report\n\n")
        f.write(f"- **Total influencers analyzed:** {total}\n")
        f.write(f"- **Top platform by count:** {plat_top['Platform']} ({plat_top['Count']})\n")
        f.write(f"- **Most common niche:** {most_common_niche['Niche']} ({most_common_niche['Count']})\n")
        f.write(f"- **Engagement split:** {eng_split}\n\n")

        if not follower_stats.empty:
            f.write("## Followers (approx.) by Platform\n\n")
            f.write(follower_stats.to_markdown(index=True))
            f.write("\n\n")

        f.write("## Figures\n")
        f.write("- `data/figures/platform_counts.png`\n")
        f.write("- `data/figures/engagement_distribution.png`\n")
        f.write("- `data/figures/niche_top10.png`\n")
        f.write("- `data/figures/top15_by_followers.png`\n")
        f.write("- `data/figures/followers_distribution_by_platform.png`\n")

    print("✅ Saved figures →", FIG_DIR.resolve())
    print("✅ Saved summaries →", (PROC_DIR / "platform_counts.csv").resolve())
    print("✅ Saved report →", report_path.resolve())

if __name__ == "__main__":
    main()
