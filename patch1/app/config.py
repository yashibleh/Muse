"""Central configuration. All tunable constants live here (no magic numbers in logic modules)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Version strings are written into every model/analysis metadata object for traceability.
PREPROCESSING_VERSION = "pp0.1"
FEATURE_VERSION = "fv0.1"
TAXONOMY_VERSION = "tx0.1"
EMBEDDING_VERSION = "ce0.1"
PIPELINE_VERSION = "muse-pipeline-0.1"


def _path(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, default))
    return p if p.is_absolute() else PROJECT_ROOT / p


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 22050
    allowed_extensions: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg")
    max_file_mb: float = float(os.environ.get("MUSE_MAX_UPLOAD_MB", "50"))
    min_duration_s: float = 3.0          # below this, 5 s context windows are meaningless
    max_duration_s: float = 900.0        # 15 min cap keeps synchronous analysis bounded
    min_source_sample_rate: int = 8000
    max_channels: int = 8
    clipping_level: float = 0.999        # |sample| >= this counts as clipped
    clipping_warn_ratio: float = 0.001
    silent_peak: float = 1e-4            # peak below this = digital silence -> refuse analysis
    quiet_peak: float = 0.02             # peak below this = "extremely quiet" -> gain applied (recorded)
    quiet_target_peak: float = 0.1
    silence_dbfs: float = -50.0          # frame RMS below this counts as silent


@dataclass(frozen=True)
class FeatureConfig:
    n_fft: int = 2048
    hop_length: int = 512
    n_mfcc: int = 13
    n_mels: int = 64
    step_s: float = 0.5                  # annotation / analysis step
    context_s: float = 5.0               # causal context window ending at each timestamp
    recent_s: float = 1.0                # "recent change" horizon inside the window
    version: str = FEATURE_VERSION


@dataclass(frozen=True)
class SequenceConfig:
    length: int = 20                     # 20 steps x 0.5 s = 10 s of context


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = int(os.environ.get("MUSE_SEED", "42"))
    test_size: float = 0.2
    cv_folds: int = 5
    primary_model: str = "hist_gradient_boosting"   # configured default, NOT chosen by metrics
    dataset_name: str = "DEAM"


@dataclass(frozen=True)
class EmotionConfig:
    """Hyper-parameters of the *prototype interpretation* layer. All are unvalidated design choices."""
    smooth_steps: int = 5                # centred moving average on arousal/valence
    lookback_steps: int = 20             # descriptors (volatility, persistence, trend) look back 10 s
    volatility_scale: float = 0.05       # mean per-step (a,v) movement mapped to volatility 1.0
    dispersion_scale: float = 0.3        # (a,v) spread in lookback mapped to persistence 0.0
    trend_scale: float = 0.3             # (a,v) change over lookback mapped to trend +-1
    recurrence_min_gap_steps: int = 16   # earlier windows must be >= 8 s away to count as a "return"
    arousal_weight: float = 1.2          # intensity = weighted radius from neutral
    valence_weight: float = 0.8
    prototype_sigma: float = 0.35        # kernel width in normalised [0,1] dimension units
    softmax_temperature: float = 0.02    # on mean squared normalised distance
    probability_smooth_steps: int = 5    # smoothing of emotion probabilities before argmax
    min_region_s: float = 4.0            # regions shorter than this are merged into neighbours
    # uncertainty mixing weights (sum to 1)
    w_ambiguity: float = 0.30
    w_distance: float = 0.20
    w_model: float = 0.15
    w_instability: float = 0.10
    w_error: float = 0.25                    # measured held-out regressor error (constant per track)
    model_disagreement_scale: float = 0.15   # std between regressors mapped to uncertainty 1.0
    regressor_error_scale: float = 0.3       # held-out RMSE mapped to error-uncertainty 1.0
    warmup_penalty: float = 0.15             # extra uncertainty before a full context window exists
    narrow_range_span: float = 0.5           # 5th-95th percentile span of arousal AND valence below this => flag
    confidence_levels: tuple[float, float] = (0.4, 0.7)  # low < 0.4 <= medium < 0.7 <= high


@dataclass(frozen=True)
class TransitionConfig:
    lag_steps: int = 6                   # compare mean state before/after t over 3 s
    min_strength: float = 0.25
    min_distance_steps: int = 8          # non-maximum suppression distance (4 s)
    strength_scale: float = 0.5          # (a,v,intensity) distance mapped to strength 1.0
    abrupt_concentration: float = 0.35   # share of change happening in one step => abrupt
    reversal_cosine: float = -0.5
    reversal_min_move: float = 0.1
    buildup_min_delta: float = 0.15
    top_features: int = 4


@dataclass(frozen=True)
class MomentConfig:
    weights: tuple[float, float, float, float, float] = (0.35, 0.3, 0.15, 0.1, 0.1)
    # order: intensity, transition strength, feature change, uncertainty spike, reversal bonus
    min_score: float = 0.35
    min_distance_s: float = 8.0
    max_moments: int = 10


@dataclass(frozen=True)
class SimilarityConfig:
    weights: tuple[float, float, float] = (0.3, 0.3, 0.4)   # acoustic, emotional, trajectory
    dtw_band_fraction: float = 0.25
    dtw_max_points: int = 200
    dtw_scale: float = 0.5               # DTW distance -> similarity via exp(-d / scale)
    embedding_components: int = 16


@dataclass(frozen=True)
class Settings:
    database_url: str = os.environ.get("MUSE_DATABASE_URL", "sqlite:///./muse.db")
    upload_dir: Path = field(default_factory=lambda: _path("MUSE_UPLOAD_DIR", "data/uploads"))
    model_dir: Path = field(default_factory=lambda: _path("MUSE_MODEL_DIR", "models"))
    experiment_dir: Path = field(default_factory=lambda: _path("MUSE_EXPERIMENT_DIR", "experiments"))
    processed_dir: Path = field(default_factory=lambda: _path("MUSE_PROCESSED_DIR", "datasets/processed"))
    deam_root: Path = field(default_factory=lambda: _path("MUSE_DEAM_ROOT", "datasets/raw/DEAM"))
    emotion_config_path: Path | None = (
        _path("MUSE_EMOTION_CONFIG", "") if os.environ.get("MUSE_EMOTION_CONFIG") else None
    )
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    emotion: EmotionConfig = field(default_factory=EmotionConfig)
    transition: TransitionConfig = field(default_factory=TransitionConfig)
    moment: MomentConfig = field(default_factory=MomentConfig)
    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)


settings = Settings()
