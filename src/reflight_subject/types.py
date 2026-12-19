"""Public result types. Plain dataclasses + numpy, no framework types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

BBox = tuple[float, float, float, float]  # x0, y0, x1, y1 in original-image pixels
Point = tuple[float, float]  # x, y in original-image pixels


@dataclass(frozen=True)
class Setting:
    """(a) What kind of photo this is."""

    label: str  # e.g. "portrait", "pet", "product"
    confidence: float  # softmax probability of `label` among all setting labels
    environment: str  # "indoor" | "outdoor"
    environment_confidence: float
    scores: dict[str, float]  # every setting label -> probability, sorted descending

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "environment": self.environment,
            "environment_confidence": round(self.environment_confidence, 4),
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
        }


@dataclass(frozen=True)
class Part:
    """(b) One thing found in the photo."""

    label: str  # COCO class name, or "face"
    score: float
    bbox: BBox

    def to_dict(self, size: tuple[int, int]) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": round(self.score, 4),
            "bbox": _round(self.bbox),
            "bbox_norm": _round(_norm_bbox(self.bbox, size), 4),
        }


@dataclass(frozen=True, eq=False)  # holds a numpy mask: identity equality
class Subject:
    """(c) The region that should receive camera focus."""

    label: str  # class of the chosen subject ("person", "cat", "salient region", ...)
    bbox: BBox
    focus_point: Point  # guaranteed to lie inside `mask`
    confidence: float  # 0..1, margin-aware: low when runner-up scored almost as high
    reason: (
        str  # human-readable decision trail, e.g. "portrait → person → eye (face 1/2)"
    )
    mask: np.ndarray = field(repr=False)  # bool HxW in original-image resolution
    members: tuple[
        Part, ...
    ] = ()  # >1 when several parts form one subject (group shot)

    def to_dict(self, size: tuple[int, int]) -> dict[str, Any]:
        w, h = size
        return {
            "label": self.label,
            "bbox": _round(self.bbox),
            "bbox_norm": _round(_norm_bbox(self.bbox, size), 4),
            "focus_point": _round(self.focus_point),
            "focus_point_norm": _round(
                (self.focus_point[0] / w, self.focus_point[1] / h), 4
            ),
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "members": [m.to_dict(size) for m in self.members],
        }


@dataclass(frozen=True)
class Result:
    size: tuple[int, int]  # (width, height) of the input after EXIF orientation
    setting: Setting | None
    parts: list[Part]
    subject: Subject | None
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (masks omitted)."""
        return {
            "size": list(self.size),
            "setting": self.setting.to_dict() if self.setting else None,
            "parts": [p.to_dict(self.size) for p in self.parts],
            "subject": self.subject.to_dict(self.size) if self.subject else None,
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }


def _norm_bbox(b: BBox, size: tuple[int, int]) -> BBox:
    w, h = size
    return (b[0] / w, b[1] / h, b[2] / w, b[3] / h)


def _round(values, ndigits: int = 1) -> list[float]:
    return [round(float(v), ndigits) for v in values]
