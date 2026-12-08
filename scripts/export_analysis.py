"""Export a stored analysis (from the database) to frontend JSON. Usage: python -m scripts.export_analysis ANALYSIS_ID out.json"""
from __future__ import annotations

import json
import sys

from app.database.database import SessionLocal
from app.database import repositories as repo

if __name__ == "__main__":
    with SessionLocal() as s:
        a = repo.get_analysis(s, int(sys.argv[1]))
        if not a or not a.payload:
            raise SystemExit("Analysis not found or not complete.")
        open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(a.payload, indent=2))
        print("exported")
