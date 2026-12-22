import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.news_collector import ingest_all

if __name__ == "__main__":
    result = ingest_all()
    print(f"Fetched {result['fetched']} records; added {result['added']} new records.")
    for error in result["errors"]:
        print(f"WARNING: {error}")

