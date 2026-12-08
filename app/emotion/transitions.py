"""Emotional transition detection (gradual / abrupt / reversal / build-up / release)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from app.config import TransitionConfig
from app.emotion.trajectory import Trajectory


@dataclass
class Transition:
    time: float
    from_state: str
    to_state: str
    strength: float
    duration: float
    kind: str                                   # "gradual" | "abrupt"
    tags: list[str] = field(default_factory=list)   # subset of {"reversal","build_up","release"}
    delta_arousal: float = 0.0
    delta_valence: float = 0.0
    delta_intensity: float = 0.0
    contributing_changes: list[dict] = field(default_factory=list)
    uncertainty: float = 0.0
    index: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def state_matrix(traj: Trajectory) -> np.ndarray:
    return traj.frame[["arousal", "valence", "intensity"]].to_numpy()


def step_changes(traj: Trajectory, z_features: pd.DataFrame | None) -> pd.DataFrame:
    """Consecutive-step changes: arousal, valence, intensity, feature space, emotional state."""
    f = traj.frame
    n = len(f)
    out = pd.DataFrame({"time": f["time"].to_numpy()})
    for col in ("arousal", "valence", "intensity"):
        d = np.zeros(n)
        if n > 1:
            d[1:] = np.diff(f[col].to_numpy())
        out[f"d_{col}"] = d
    fd = np.zeros(n)
    if z_features is not None and n > 1:
        Z = np.nan_to_num(z_features.to_numpy(dtype=float))
        fd[1:] = np.linalg.norm(np.diff(Z, axis=0), axis=1) / np.sqrt(max(Z.shape[1], 1))
    out["d_features"] = fd
    lab = f["emotion"].to_numpy()
    out["state_changed"] = np.r_[False, lab[1:] != lab[:-1]] if n > 1 else np.zeros(n, dtype=bool)
    out["step_distance"] = np.sqrt(out["d_arousal"] ** 2 + out["d_valence"] ** 2 + out["d_intensity"] ** 2)
    return out


def strength_curve(S: np.ndarray, cfg: TransitionConfig) -> np.ndarray:
    """Distance between mean state before and after each step (window = lag), scaled to [0, 1]."""
    n = len(S)
    k = max(1, min(cfg.lag_steps, n // 2))
    out = np.zeros(n)
    for i in range(1, n):
        before, after = S[max(0, i - k):i].mean(axis=0), S[i:i + k].mean(axis=0)
        out[i] = np.linalg.norm(after - before)
    return np.clip(out / cfg.strength_scale, 0.0, 1.0)


def _duration(S: np.ndarray, times: np.ndarray, i: int, k: int) -> float:
    lo, hi = max(0, i - k), min(len(S) - 1, i + k)
    if hi <= lo:
        return 0.0
    d = np.linalg.norm(S[lo:hi + 1] - S[lo], axis=1)
    total = d.max()
    if total <= 1e-9:
        return 0.0
    t10 = np.argmax(d >= 0.1 * total)
    t90 = np.argmax(d >= 0.9 * total)
    return float(max(0.0, times[lo + t90] - times[lo + t10]))


def detect_transitions(traj: Trajectory, z_features: pd.DataFrame | None,
                       cfg: TransitionConfig) -> tuple[list[Transition], np.ndarray, pd.DataFrame]:
    """Return (transitions, strength_curve, step_changes). Empty list for trajectories < 3 points."""
    f, n = traj.frame, len(traj.frame)
    steps = step_changes(traj, z_features)
    if n < 3:
        return [], np.zeros(n), steps
    S, times = state_matrix(traj), f["time"].to_numpy()
    strength = strength_curve(S, cfg)
    peaks, _ = find_peaks(strength, height=cfg.min_strength, distance=cfg.min_distance_steps)
    k = max(1, min(cfg.lag_steps, n // 2))
    out: list[Transition] = []
    for i in peaks:
        b, a = slice(max(0, i - k), i), slice(i, min(n, i + k))
        before, after = S[b].mean(axis=0), S[a].mean(axis=0)
        delta = after - before
        span = slice(max(0, i - k), min(n, i + k + 1))
        step_d = steps["step_distance"].to_numpy()[span]
        concentration = float(step_d.max() / (step_d.sum() + 1e-9))
        kind = "abrupt" if concentration >= cfg.abrupt_concentration else "gradual"
        tags: list[str] = []
        pre, post = S[i] - S[max(0, i - k)], S[min(n - 1, i + k)] - S[i]
        pre2, post2 = pre[:2], post[:2]     # arousal/valence direction
        if np.linalg.norm(pre2) > cfg.reversal_min_move and np.linalg.norm(post2) > cfg.reversal_min_move:
            cos = float(pre2 @ post2 / (np.linalg.norm(pre2) * np.linalg.norm(post2)))
            if cos <= cfg.reversal_cosine:
                tags.append("reversal")
        if delta[2] >= cfg.buildup_min_delta and delta[0] > 0:
            tags.append("build_up")
        if delta[2] <= -cfg.buildup_min_delta and delta[0] < 0 and before[2] >= 0.4:
            tags.append("release")
        pb, pa = traj.probabilities[b].mean(axis=0), traj.probabilities[a].mean(axis=0)
        changes: list[dict] = []
        if z_features is not None:
            Z = z_features.to_numpy(dtype=float)
            diff = np.nanmean(Z[a], axis=0) - np.nanmean(Z[b], axis=0)
            for j in np.argsort(-np.abs(np.nan_to_num(diff)))[:cfg.top_features]:
                changes.append({"feature": str(z_features.columns[j]),
                                "direction": "increase" if diff[j] > 0 else "decrease",
                                "magnitude_z": round(float(abs(diff[j])), 3)})
        out.append(Transition(
            time=float(times[i]), from_state=traj.emotions[int(pb.argmax())], to_state=traj.emotions[int(pa.argmax())],
            strength=float(strength[i]), duration=_duration(S, times, i, k), kind=kind, tags=tags,
            delta_arousal=float(delta[0]), delta_valence=float(delta[1]), delta_intensity=float(delta[2]),
            contributing_changes=changes, uncertainty=float(f["uncertainty"].to_numpy()[span].mean()), index=int(i)))
    return out, strength, steps
