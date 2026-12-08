"""File-based model registry: scans models/**/metadata.json. Nothing is reported unless it exists on disk."""
from __future__ import annotations

import json
from pathlib import Path

from app.models.base import TrainedModel, _vtuple, load_model


class ModelRegistry:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def entries(self) -> list[dict]:
        out = []
        for meta in sorted(self.root.rglob("metadata.json")):
            d = json.loads(meta.read_text(encoding="utf-8"))
            d["path"] = str(meta.parent.relative_to(self.root))
            out.append(d)
        return out

    def _dir(self, kind: str, target: str) -> Path:
        if kind == "embedding":
            return self.root / "embeddings"
        return self.root / ("temporal" if kind == "temporal" else "classical") / target

    def latest_version(self, kind: str, target: str) -> str | None:
        parent = self._dir(kind, target)
        if not parent.exists():
            return None
        vs = sorted((d.name for d in parent.iterdir() if d.is_dir() and d.name.startswith("v")), key=_vtuple)
        return vs[-1] if vs else None

    def load_family(self, kind: str, target: str) -> dict[str, TrainedModel]:
        """All candidate models of the latest version for (kind, target); {} if none trained."""
        v = self.latest_version(kind, target)
        if v is None:
            return {}
        base = self._dir(kind, target) / v
        return {d.name: load_model(d) for d in sorted(base.iterdir()) if (d / "model.joblib").exists()}

    def summary(self, primary: str) -> dict:
        entries = self.entries()
        return {"models": entries, "primary_model_name": primary,
                "trained": bool(entries) or "Not trained yet"}
