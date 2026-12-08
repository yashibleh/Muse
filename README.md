# Muse backend — emotional trajectories of music (research prototype)

Muse asks: *how does a piece of music move through an emotional space over time, what acoustic evidence
accompanies those changes, and how similar is that journey to another piece?*

## Honest layer separation (read first)

| Layer | What it is | Status |
|---|---|---|
| A. Arousal, valence | **Supervised** regressors trained on DEAM's real dynamic annotations | Trained only after you run training; otherwise "Not trained yet" |
| B. Temporal representation | Sequence features (20 steps ≈ 10 s) + trajectory/transition/moment/region logic | Derived from layer A outputs |
| Intensity | Weighted distance from neutral (arousal, valence) | Derived metric, not a human label |
| C. Higher-order emotions | **`prototype_interpretation`**: similarity to explicit, editable prototype vectors | Research hypotheses, unvalidated. NOT supervised. DEAM has no such labels |

Every API response carries a `provenance` block and `notice`. No metrics are shipped: every number must come
from an experiment you ran (see `experiments/`). If nothing is trained, endpoints say "Not trained yet".

## Setup (Windows PowerShell shown; Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # then set MUSE_DEAM_ROOT
```
No PyTorch/TensorFlow is needed. (MP3 decoding uses librosa/soundfile; install ffmpeg if an MP3 fails to decode.)

## Data: DEAM

Download DEAM yourself (see `datasets/DATASETS.md` for provenance and the unresolved license/URL items) and
extract to `datasets/raw/DEAM` (or set `MUSE_DEAM_ROOT`). The folder must contain the dynamic `arousal.csv` /
`valence.csv` (path containing "dynamic") and the audio `{song_id}.mp3` files.

## Run

```powershell
python -m scripts.prepare_deam --limit 20     # smoke run on a few real songs first
python -m scripts.prepare_deam --jobs 4       # full: writes datasets/processed/deam_features.csv
python -m scripts.train_all --cv              # pointwise + temporal + embedding + importance + GroupKFold
python -m ml.evaluate predictions             # offline plots in experiments/plots
uvicorn app.main:app --reload                 # API at http://127.0.0.1:8000/docs
python -m scripts.analyze_audio path\to\your_song.mp3   # CLI analysis -> experiments/analysis_*.json
python -m pytest -q
```
API flow: `POST /api/upload` (multipart `file`) → `POST /api/analyze/{song_id}` → `GET /api/analysis/{id}`
(+ `/trajectory /emotions /segments /transitions /moments /features /embedding`) → `GET /api/similar/{song_id}`.
Similarity compares only real analyzed songs in your database.

## Methodology

- **Leakage prevention:** splits are `GroupShuffleSplit` by `song_id` (asserted disjoint); sequences are built
  *after* the split; CV is `GroupKFold` by `song_id`. Never random row splits.
- **Features:** one STFT per song; frame-level channels once; causal windows (t−5 s, t] at 0.5 s steps; 6 stats per channel
  (mean, std, min, max, slope, recent change) + onset density + beat regularity. Same code for DEAM and uploads.
- **Temporal baseline:** 20 consecutive steps → current, mean/std/min/max/range, first-to-last change, slope,
  recent-vs-earlier, volatility. The first 19 steps of a track use the pointwise model (no full context yet).
  `comparison_pointwise_vs_temporal.csv` compares both on identical test rows. No model is auto-declared best;
  the primary model is a configured default (`hist_gradient_boosting`).
- **Uncertainty:** mix of prototype ambiguity, prototype distance, regressor disagreement, local volatility.
- **Embedding:** `classical_audio_embedding` = standardised song-level features + PCA (not a deep embedding).
- **Versions:** models are saved to `models/{classical,temporal}/<target>/vX.Y/<model>/` and never overwritten.
  Reproducibility record (python/package versions, seed, window, sequence length, split) is in every experiment JSON.
- **Tunables** (all unvalidated design choices) live in `app/config.py`; prototypes in `app/emotion/taxonomy.py`
  and can be extended via `MUSE_EMOTION_CONFIG` JSON.

## Research notes / limitations

Emotional perception varies between listeners and cultures; genre changes acoustic–emotional relationships;
DEAM labels are human annotations, not objective truth; valence/arousal cannot fully describe higher-order
emotions; prototype emotions are hypotheses until validated with human annotation; nostalgia in particular is a
speculative recurrence-based hypothesis. Key, tempo and beat estimates are algorithmic and can be wrong.
Outputs use associative language ("associated with", "acoustic evidence suggests"), never causal claims.

## Known gaps in v0.1

Temporal feature importance is not implemented (only pointwise RF/permutation). Analysis runs synchronously.
Higher-order classifier does not exist until a real human-annotated dataset is collected/integrated.
