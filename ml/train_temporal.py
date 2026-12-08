"""Train temporal (20-step sequence) regressors and compare with pointwise models on identical rows.

Usage: python -m ml.train_temporal [--version v0.1]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from app.config import settings
from app.datasets.deam import DEAM_PROVENANCE
from app.datasets.sequences import build_sequences, sequence_feature_names
from app.models.base import ModelMetadata, next_version, now_iso, save_model
from app.models.temporal import candidate_models
from ml.common import base_cols_from, feature_cols, group_split, load_table, regression_metrics, split_record
from ml.experiments import log_experiment


def main(version: str | None = None) -> None:
    cfg = settings
    df = load_table(cfg).dropna(subset=["arousal", "valence"]).reset_index(drop=True)
    tr, te = group_split(df, cfg.training.seed, cfg.training.test_size)      # split by song FIRST
    split = split_record(df, tr, te, cfg.training.seed, cfg.training.test_size)
    bcols, L, step = base_cols_from(df), cfg.sequence.length, cfg.features.step_s
    Xtr, ytr, mtr = build_sequences(df.iloc[tr], bcols, L, step)
    Xte, yte, mte = build_sequences(df.iloc[te], bcols, L, step)
    if len(Xtr) == 0 or len(Xte) == 0:
        raise RuntimeError("Not enough consecutive annotation steps to build sequences.")
    names = sequence_feature_names(bcols)
    pcols = feature_cols(df)
    rows = []
    for target in ("arousal", "valence"):
        parent = cfg.model_dir / "temporal" / target
        ver = next_version(parent, version)
        # pointwise reference on exactly the same test rows
        pw_dir = cfg.model_dir / "classical" / target
        for name, est in candidate_models(cfg.training.seed).items():
            est.fit(Xtr, ytr[target].to_numpy())
            p = est.predict(Xte)
            m = regression_metrics(yte[target], p)
            meta = ModelMetadata(name=name, kind="temporal", target=target, version=ver, dataset=cfg.training.dataset_name,
                                 feature_version=cfg.features.version, training_date=now_iso(), metrics=m,
                                 parameters={"sequence_length": L, "step_s": step, **{k: str(v) for k, v in est.get_params(deep=False).items()}},
                                 n_train_songs=split["n_train_songs"], n_test_songs=split["n_test_songs"],
                                 feature_names=names, seed=cfg.training.seed, provenance=DEAM_PROVENANCE,
                                 notes="Base features for sequences: window means + onset_density + beat_regularity.")
            save_model(est, meta, parent / ver / name)
            log_experiment(cfg, f"temporal_{target}", name, meta.parameters, cfg.training.dataset_name, m, split)
            rows.append({"target": target, "model": name, "kind": "temporal", "n_test_rows": len(Xte), **m})
        # fair pointwise comparison: fit on training rows that have full sequences, test on same rows
        idx_tr, idx_te = mtr["row_index"].to_numpy(), mte["row_index"].to_numpy()
        for name, est in candidate_models(cfg.training.seed).items():
            est.fit(df.loc[idx_tr, pcols].to_numpy(dtype=float), df.loc[idx_tr, target].to_numpy())
            p = est.predict(df.loc[idx_te, pcols].to_numpy(dtype=float))
            rows.append({"target": target, "model": name, "kind": "pointwise(same rows)", "n_test_rows": len(idx_te),
                         **regression_metrics(df.loc[idx_te, target], p)})
    comp = pd.DataFrame(rows)
    out = cfg.experiment_dir / "comparison_pointwise_vs_temporal.csv"
    comp.to_csv(out, index=False)
    print(comp.round(4).to_string(index=False))
    print(json.dumps({"saved": str(out), "note": "Metrics are reported as measured; no model is declared best."}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=None)
    main(ap.parse_args().version)
