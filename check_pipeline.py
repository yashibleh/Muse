import pandas as pd
from app.analysis.pipeline import ModelBundle, analyze_song
from app.config import settings
from app.datasets.deam import audio_path_for
from app.emotion.taxonomy import Taxonomy
from app.models.registry import ModelRegistry

pred = pd.read_csv("experiments/predictions_pointwise_arousal_v0.1.csv")  # held-out songs only
ann = pd.read_csv("datasets/processed/deam_features.csv", usecols=["song_id", "timestamp", "arousal", "valence"])
means = pred.groupby("song_id")["actual"].mean().sort_values()
picks = list(means.index[:3]) + list(means.index[-3:])   # 3 lowest + 3 highest arousal

reg = ModelRegistry(settings.model_dir)
bundle = ModelBundle.load(reg, settings.training.primary_model)
tax = Taxonomy.load(settings.emotion_config_path)
for sid in picks:
    res = analyze_song(audio_path_for(settings.deam_root, int(sid)), bundle, settings, tax, reg)
    t = pd.DataFrame(res.payload["trajectory"]).assign(timestamp=lambda d: d["time"])
    a = ann[ann.song_id == sid].merge(t, on="timestamp", suffixes=("_true", "_pred"))
    print(sid, f"arousal true {a.arousal_true.mean():+.2f} pred {a.arousal_pred.mean():+.2f} | "
               f"valence true {a.valence_true.mean():+.2f} pred {a.valence_pred.mean():+.2f}")