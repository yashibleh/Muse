"""Build datasets/processed/deam_features.csv from a real DEAM download.

Usage: python -m scripts.prepare_deam [--limit N] [--jobs J]
"""
from __future__ import annotations

import argparse
import json
import logging

from app.config import settings
from app.datasets.deam import (DEAM_PROVENANCE, align_annotations, find_annotation_files, read_dynamic_annotations)
from app.datasets.preprocessing import build_feature_table

logging.basicConfig(level=logging.INFO)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="process only the first N songs (smoke runs)")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    a_csv, v_csv = find_annotation_files(settings.deam_root)
    aligned, report = align_annotations(read_dynamic_annotations(a_csv, "arousal"), read_dynamic_annotations(v_csv, "valence"))
    print("Alignment:", json.dumps(report.to_dict(), indent=2))
    table, skipped = build_feature_table(aligned, settings.deam_root, settings, args.jobs, args.limit)
    out = settings.processed_dir / "deam_features.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    (settings.processed_dir / "deam_features.meta.json").write_text(json.dumps({
        "provenance": DEAM_PROVENANCE, "alignment": report.to_dict(), "skipped_song_ids": skipped,
        "feature_version": settings.features.version, "sample_rate": settings.audio.sample_rate,
        "step_s": settings.features.step_s, "context_s": settings.features.context_s,
        "n_rows": len(table), "n_songs": int(table["song_id"].nunique())}, indent=2), encoding="utf-8")
    print(f"Wrote {out} ({len(table)} rows, {table['song_id'].nunique()} songs; skipped {len(skipped)}).")


if __name__ == "__main__":
    main()
