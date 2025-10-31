import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")
RAW_JSON = BASE_DIR / "data" / "raw" / "influencers.json"
FINAL_CSV = BASE_DIR / "data" / "processed" / "influencers_final.csv"
LOGS_FILE = BASE_DIR / "logs.txt"

# Create directories
RAW_JSON.parent.mkdir(parents=True, exist_ok=True)
FINAL_CSV.parent.mkdir(parents=True, exist_ok=True)

# Validation
if not PERPLEXITY_API_KEY:
    raise ValueError("❌ PERPLEXITY_API_KEY not set in .env!")

# API Settings
PERPLEXITY_MODEL = "sonar"
MAX_TOKENS = 3000
TEMPERATURE = 0.1
INFLUENCERS_TARGET = 60