"""Train pointwise valence regressors on DEAM. Usage: python -m ml.train_valence [--version v0.1]"""
from __future__ import annotations

import argparse

from ml.train_arousal import train_pointwise

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    train_pointwise("valence", ap.parse_args().version)
