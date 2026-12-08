"""Train everything on the prepared DEAM table: pointwise -> temporal -> embedding -> feature importance.

Usage: python -m scripts.train_all [--cv]
"""
from __future__ import annotations

import argparse

from ml import cross_validation, feature_importance, train_embedding, train_temporal
from ml.train_arousal import train_pointwise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true", help="also run GroupKFold cross-validation")
    args = ap.parse_args()
    train_pointwise("arousal"); train_pointwise("valence")
    train_temporal.main(); train_embedding.main(); feature_importance.main()
    if args.cv:
        cross_validation.main()


if __name__ == "__main__":
    main()
