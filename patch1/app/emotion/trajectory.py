"""Trajectory engine: time -> emotional state -> next emotional state (time is never collapsed)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.config import EmotionConfig
from app.emotion.intensity import analyze_intensity
from app.emotion.prototypes import PrototypeScorer
from app.emotion.taxonomy import DIM_NAMES
from app.emotion.uncertainty import combine_uncertainty, confidence_level
from app.utils import moving_average, pct_rank


@dataclass
class TrackActivity:
    """Track-relative acoustic activity series (each in [0, 1], percentile within the track)."""
    spectral_activity: np.ndarray
    rhythmic_activity: np.ndarray
    harmonic_stability: np.ndarray
    recurrence: np.ndarray

    @classmethod
    def neutral(cls, n: int) -> "TrackActivity":
        h = np.full(n, 0.5)
        return cls(h, h.copy(), h.copy(), np.zeros(n))


def activity_from_windows(win: pd.DataFrame, cfg: EmotionConfig) -> TrackActivity:
    """Derive activity descriptors from the window-feature table of ONE track."""
    n = len(win)
    if n < 3:
        return TrackActivity.neutral(n)
    spec = 0.5 * pct_rank(win["spectral_flux__mean"].to_numpy()) + \
        0.5 * pct_rank(win["spectral_centroid__mean"].to_numpy())
    rhythm = pct_rank(win["onset_density"].to_numpy())
    chroma = win[[c for c in win.columns if c.startswith("chroma_") and c.endswith("__mean")]].to_numpy()
    delta = np.zeros(n)
    delta[1:] = np.linalg.norm(np.diff(chroma, axis=0), axis=1)
    harm = 1.0 - pct_rank(moving_average(delta, 3))
    # recurrence: cosine similarity of standardised chroma+MFCC means to earlier, distant windows
    cols = [c for c in win.columns if c.endswith("__mean") and (c.startswith("chroma_") or c.startswith("mfcc_"))]
    M = win[cols].to_numpy(dtype=float)
    M = (M - np.nanmean(M, axis=0)) / (np.nanstd(M, axis=0) + 1e-9)
    M = np.nan_to_num(M)
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    S = Mn @ Mn.T
    gap = cfg.recurrence_min_gap_steps
    rec = np.zeros(n)
    for i in range(gap, n):
        rec[i] = max(0.0, float(S[i, : i - gap + 1].max()))
    return TrackActivity(spec, rhythm, harm, rec)


def compute_descriptors(times: np.ndarray, a: np.ndarray, v: np.ndarray, inten: np.ndarray,
                        act: TrackActivity, cfg: EmotionConfig) -> pd.DataFrame:
    """Causal (lookback) descriptors: volatility, persistence, trends, prior tension."""
    n, L = len(times), cfg.lookback_steps
    vol, per, vt, at, prior = (np.zeros(n) for _ in range(5))
    step_move = np.zeros(n)
    if n > 1:
        step_move[1:] = np.hypot(np.diff(a), np.diff(v))
    tension_like = np.sqrt(np.clip(a, 0, 1) * np.clip(-v, 0, 1))
    for i in range(n):
        lo = max(0, i - L + 1)
        seg_a, seg_v = a[lo:i + 1], v[lo:i + 1]
        if len(seg_a) > 1:
            vol[i] = np.clip(step_move[lo + 1:i + 1].mean() / cfg.volatility_scale, 0, 1)
            spread = np.hypot(seg_a - seg_a.mean(), seg_v - seg_v.mean()).mean()
            per[i] = 1.0 - np.clip(spread / cfg.dispersion_scale, 0, 1)
            vt[i] = np.clip((seg_v[-1] - seg_v[0]) / cfg.trend_scale, -1, 1)
            at[i] = np.clip((seg_a[-1] - seg_a[0]) / cfg.trend_scale, -1, 1)
        else:
            per[i] = 1.0
        prior[i] = tension_like[max(0, i - L):i].mean() if i > 0 else 0.0
    return pd.DataFrame({
        "valence": v, "arousal": a, "intensity": inten, "volatility": vol, "persistence": per,
        "valence_trend": vt, "arousal_trend": at,
        "spectral_activity": act.spectral_activity, "rhythmic_activity": act.rhythmic_activity,
        "harmonic_stability": act.harmonic_stability, "prior_tension": prior,
        "recurrence": act.recurrence}, columns=list(DIM_NAMES))


@dataclass
class Trajectory:
    frame: pd.DataFrame            # one row per timestamp
    emotions: list[str]
    probabilities: np.ndarray      # (n, E) smoothed
    contributions: np.ndarray      # (n, E, D)
    dims: tuple[str, ...]


def build_trajectory(times: np.ndarray, arousal: np.ndarray, valence: np.ndarray,
                     model_disagreement: np.ndarray, activity: TrackActivity | None,
                     scorer: PrototypeScorer, cfg: EmotionConfig, regressor_error: float = 0.0) -> Trajectory:
    """Assemble the full per-timestamp trajectory from regressor outputs."""
    times = np.asarray(times, dtype=float)
    n = len(times)
    if n == 0:
        raise ValueError("Cannot build a trajectory from zero timestamps.")
    a = np.clip(moving_average(arousal, cfg.smooth_steps), -1, 1)
    v = np.clip(moving_average(valence, cfg.smooth_steps), -1, 1)
    ir = analyze_intensity(times, a, v, cfg)
    desc = compute_descriptors(times, a, v, ir.intensity, activity or TrackActivity.neutral(n), cfg)
    res = scorer.score(desc.to_numpy())
    probs = moving_average(res.probabilities, cfg.probability_smooth_steps)
    probs = probs / probs.sum(axis=1, keepdims=True)
    unc = combine_uncertainty(probs, res.distances, np.asarray(model_disagreement, float),
                              desc["volatility"].to_numpy(), cfg, regressor_error)
    top = probs.argmax(axis=1)
    frame = desc.copy()
    frame.insert(0, "time", times)
    frame["intensity_change"], frame["intensity_slope"] = ir.change, ir.slope
    frame["is_intensity_peak"] = ir.is_peak
    frame["emotion"] = [res.emotions[i] for i in top]
    frame["emotion_probability"] = probs[np.arange(n), top]
    frame["uncertainty"] = unc["uncertainty"]
    frame["confidence"] = unc["confidence"]
    frame["confidence_level"] = [confidence_level(c, cfg) for c in unc["confidence"]]
    for k in ("ambiguity", "prototype_distance", "model_disagreement", "instability", "regressor_error"):
        frame[f"unc_{k}"] = unc[k]
    return Trajectory(frame, res.emotions, probs, res.contributions, res.dims)


def apply_warmup_penalty(traj: Trajectory, context_s: float, cfg: EmotionConfig) -> None:
    """Steps earlier than one context window have truncated windows (the models never saw such windows in
    DEAM training, which starts at 15 s). Flag them and add extra uncertainty. Modifies traj.frame in place."""
    f = traj.frame
    warm = (f["time"] < context_s).to_numpy()
    f["warmup"] = warm
    f["uncertainty"] = np.clip(f["uncertainty"].to_numpy() + cfg.warmup_penalty * warm, 0.0, 1.0)
    f["confidence"] = 1.0 - f["uncertainty"]
    f["confidence_level"] = [confidence_level(c, cfg) for c in f["confidence"]]
