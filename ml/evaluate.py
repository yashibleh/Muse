"""Offline evaluation plots (research/debugging). Usage:
    python -m ml.evaluate predictions            # actual-vs-predicted + residuals from saved test predictions
    python -m ml.evaluate analysis path/to.json  # trajectory/intensity/transitions/regions from an analysis export
    python -m ml.evaluate embeddings             # PCA scatter of stored song embeddings (needs analyzed songs)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.config import settings
from ml.common import regression_metrics

OUT = settings.experiment_dir / "plots"


def plot_predictions() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(settings.experiment_dir.glob("predictions_pointwise_*.csv"))
    if not files:
        print("Not trained yet: no saved predictions."); return
    for f in files:
        df = pd.read_csv(f)
        target = f.stem.split("_")[2]
        for model in [c for c in df.columns if c not in ("song_id", "timestamp", "actual")]:
            m = regression_metrics(df["actual"], df[model])
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            ax[0].scatter(df["actual"], df[model], s=4, alpha=.3); ax[0].plot([-1, 1], [-1, 1], "k--", lw=1)
            ax[0].set(xlabel=f"actual {target}", ylabel="predicted", title=f"{model} (R2={m['r2']:.3f}, MAE={m['mae']:.3f})")
            ax[1].hist(df[model] - df["actual"], bins=50); ax[1].set(title="residuals", xlabel="pred - actual")
            fig.tight_layout(); fig.savefig(OUT / f"{f.stem}_{model}.png", dpi=120); plt.close(fig)
    print(f"Plots written to {OUT}")


def plot_analysis(path: Path) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    a = json.loads(Path(path).read_text(encoding="utf-8"))
    tr = pd.DataFrame(a["trajectory"])
    fig, ax = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    ax[0].plot(tr["time"], tr["arousal"], label="arousal"); ax[0].plot(tr["time"], tr["valence"], label="valence")
    ax[0].legend(); ax[0].set_title("Predicted arousal/valence (model prediction)")
    ax[1].plot(tr["time"], tr["intensity"], color="k"); ax[1].set_title("Intensity (derived metric)")
    for t in a["transitions"]:
        ax[1].axvline(t["time"], color="r", alpha=.4)
    for m in a["moments"]:
        ax[1].scatter([m["time"]], [m["intensity"]], color="orange", zorder=3)
    cmap = plt.get_cmap("tab10"); labels = sorted({r["label"] for r in a["emotions"]})
    for r in a["emotions"]:
        ax[2].axvspan(r["start"], r["end"], color=cmap(labels.index(r["label"]) % 10), alpha=.5 * r["confidence"] + .3)
        ax[2].text((r["start"] + r["end"]) / 2, .5, r["label"], ha="center", rotation=90, fontsize=8)
    ax[2].set_title("Regions (prototype interpretation)"); ax[2].set_xlabel("time (s)")
    fig.tight_layout(); out = OUT / f"analysis_{Path(path).stem}.png"; fig.savefig(out, dpi=120); print(out)


def plot_embeddings() -> None:
    from app.database.database import SessionLocal
    from app.database.repositories import all_embeddings
    from sklearn.decomposition import PCA
    with SessionLocal() as s:
        rows = all_embeddings(s)
    if len(rows) < 3:
        print("Need >= 3 analyzed songs with embeddings."); return
    X = np.array([r.vector for r in rows]); P = PCA(2).fit_transform(X)
    OUT.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6)); plt.scatter(P[:, 0], P[:, 1])
    for (x, y), r in zip(P, rows):
        plt.annotate(str(r.song_id), (x, y), fontsize=7)
    plt.title("classical_audio_embedding (PCA, 2-D view)"); plt.savefig(OUT / "embeddings_pca.png", dpi=120)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "predictions"
    {"predictions": plot_predictions, "embeddings": plot_embeddings}.get(cmd, lambda: plot_analysis(Path(sys.argv[2])))()
