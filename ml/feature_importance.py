"""Feature importance (associative, NOT causal). RF impurity importance + permutation importance on held-out songs."""
from __future__ import annotations

import pandas as pd
from sklearn.inspection import permutation_importance

from app.config import settings
from app.models.base import load_model
from ml.common import feature_cols, group_split, load_table


def main(top: int = 30) -> None:
    cfg = settings
    df = load_table(cfg).dropna(subset=["arousal", "valence"]).reset_index(drop=True)
    cols = feature_cols(df)
    _, te = group_split(df, cfg.training.seed, cfg.training.test_size)
    test = df.iloc[te].sample(min(len(te), 2000), random_state=cfg.training.seed)
    frames = []
    for target in ("arousal", "valence"):
        vdirs = sorted((cfg.model_dir / "classical" / target).glob("v*"))
        if not vdirs:
            print(f"{target}: Not trained yet."); continue
        for name in ("random_forest", "hist_gradient_boosting"):
            d = vdirs[-1] / name
            if not (d / "model.joblib").exists():
                continue
            m = load_model(d)
            X, y = test[cols].to_numpy(dtype=float), test[target]
            r = permutation_importance(m.estimator, X, y, n_repeats=3, random_state=cfg.training.seed, n_jobs=-1)
            frames.append(pd.DataFrame({"target": target, "model": name, "feature": cols, "type": "permutation",
                                        "importance": r.importances_mean}))
            if name == "random_forest":
                rf = m.estimator[-1]
                frames.append(pd.DataFrame({"target": target, "model": name, "feature": cols, "type": "impurity",
                                            "importance": rf.feature_importances_}))
    if not frames:
        return
    res = pd.concat(frames)
    res.to_csv(cfg.experiment_dir / "feature_importance.csv", index=False)
    glob = res[res.type == "permutation"].groupby("feature").importance.mean().sort_values(ascending=False)
    glob.to_csv(cfg.experiment_dir / "feature_importance_global.csv")
    print(glob.head(top).round(5).to_string())
    print("Importance indicates association with model predictions, not causation.")


if __name__ == "__main__":
    main()
