"""Analyze a real audio file from the command line (no database needed).

Usage: python -m scripts.analyze_audio path/to/song.mp3 [--out analysis.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.analysis.pipeline import ModelBundle, analyze_song
from app.config import settings
from app.emotion.taxonomy import Taxonomy
from app.models.registry import ModelRegistry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio"); ap.add_argument("--out", default=None)
    args = ap.parse_args()
    reg = ModelRegistry(settings.model_dir)
    res = analyze_song(Path(args.audio), ModelBundle.load(reg, settings.training.primary_model), settings,
                       Taxonomy.load(settings.emotion_config_path), reg)
    out = Path(args.out or settings.experiment_dir / f"analysis_{Path(args.audio).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res.payload, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print("Regions:", [(r['start'], r['end'], r['label']) for r in res.payload["emotions"]])


if __name__ == "__main__":
    main()
