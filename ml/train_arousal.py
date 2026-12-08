"""Train pointwise arousal regressors on DEAM. Usage: python -m ml.train_arousal [--version v0.1]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from app.config import settings
from app.datasets.deam import DEAM_PROVENANCE
from app.models.arousal import candidate_models
from app.models.base import ModelMetadata, next_version, now_iso, save_model
from ml.common import feature_cols, group_split, load_table, regression_metrics, split_record
from ml.experiments import log_experiment


def train_pointwise(target: str, version: str | None = None) -> dict:
    cfg = settings
    df = load_table(cfg).dropna(subset=[target])
    cols = feature_cols(df)
    tr, te = group_split(df, cfg.training.seed, cfg.training.test_size)
    split = split_record(df, tr, te, cfg.training.seed, cfg.training.test_size)
    parent = cfg.model_dir / "classical" / target
    ver = next_version(parent, version)
    results, preds = {}, {"song_id": df["song_id"].iloc[te].to_numpy(), "timestamp": df["timestamp"].iloc[te].to_numpy(),
                          "actual": df[target].iloc[te].to_numpy()}
    for name, est in candidate_models(cfg.training.seed).items():
        est.fit(df[cols].iloc[tr].to_numpy(dtype=float), df[target].iloc[tr].to_numpy())
        p = est.predict(df[cols].iloc[te].to_numpy(dtype=float))
        m = regression_metrics(df[target].iloc[te], p)
        results[name], preds[name] = m, p
        meta = ModelMetadata(name=name, kind="pointwise", target=target, version=ver, dataset=cfg.training.dataset_name,
                             feature_version=cfg.features.version, training_date=now_iso(), metrics=m,
                             parameters={k: str(v) for k, v in est.get_params(deep=False).items()},
                             n_train_songs=split["n_train_songs"], n_test_songs=split["n_test_songs"],
                             feature_names=cols, seed=cfg.training.seed, provenance=DEAM_PROVENANCE)
        save_model(est, meta, parent / ver / name)
        log_experiment(cfg, f"pointwise_{target}", name, meta.parameters, cfg.training.dataset_name, m, split)
    out_dir = cfg.experiment_dir / f"predictions_pointwise_{target}_{ver}.csv"
    pd.DataFrame(preds).to_csv(out_dir, index=False)
    print(json.dumps({"target": target, "version": ver, "metrics": results}, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    train_pointwise("arousal", ap.parse_args().version)
