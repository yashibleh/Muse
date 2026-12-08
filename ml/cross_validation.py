"""Group-aware cross-validation (GroupKFold by song_id). Usage: python -m ml.cross_validation"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import settings
from app.models.arousal import candidate_models
from ml.common import feature_cols, group_kfold, load_table, regression_metrics
from ml.experiments import log_experiment


def main() -> pd.DataFrame:
    cfg = settings
    df = load_table(cfg).dropna(subset=["arousal", "valence"]).reset_index(drop=True)
    cols, rows = feature_cols(df), []
    for target in ("arousal", "valence"):
        for name in candidate_models(cfg.training.seed):
            folds = []
            for tr, te in group_kfold(df, cfg.training.cv_folds):
                est = candidate_models(cfg.training.seed)[name]
                est.fit(df[cols].iloc[tr].to_numpy(dtype=float), df[target].iloc[tr])
                folds.append(regression_metrics(df[target].iloc[te], est.predict(df[cols].iloc[te].to_numpy(dtype=float))))
            f = pd.DataFrame(folds)
            summ = {f"{m}_{s}": float(getattr(f[m], s)(ddof=0) if s == "std" else f[m].mean()) for m in ("mae", "rmse", "r2") for s in ("mean", "std")}
            rows.append({"target": target, "model": name, **summ})
            log_experiment(cfg, f"groupkfold{cfg.training.cv_folds}_{target}", name, {"n_splits": cfg.training.cv_folds},
                           cfg.training.dataset_name, {"mae": summ["mae_mean"], "rmse": summ["rmse_mean"], "r2": summ["r2_mean"], **summ},
                           {"method": "GroupKFold(groups=song_id)", "n_splits": cfg.training.cv_folds})
    out = pd.DataFrame(rows)
    out.to_csv(cfg.experiment_dir / "cross_validation.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    main()
