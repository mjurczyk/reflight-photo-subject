"""(c) Subject selection and focus-point logic.

Pure numpy/OpenCV: no model calls happen here except through the ``refine_mask``
callback, which keeps this module unit-testable with synthetic inputs.

Pipeline:
  1. Build candidates from detections, faces and a class-agnostic saliency blob.
  2. Score every candidate:  prior(setting, class) * sqrt(det_score) * Σ wᵢ·featureᵢ
  3. Optionally merge near-equal people into one group subject.
  4. Segment the winner, then place the focus point with a class-specific rule.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .labels import label_group
from .models import Detection, Face

# --------------------------------------------------------------------------- tuning

# Base prior per class group: "how likely is this kind of thing the intended subject".
GROUP_PRIOR: dict[str, float] = {
    "person": 1.0,
    "animal": 1.0,
    "vehicle": 0.8,
    "food": 0.7,
    "object": 0.6,
    "salient": 0.45,
    "background": 0.15,
}

# Setting-specific multipliers on GROUP_PRIOR. Applied softly: the multiplier used is
# the probability-weighted mean over all settings, so an uncertain setting matters less.
SETTING_BOOST: dict[str, dict[str, float]] = {
    "portrait": {"person": 1.3},
    "group": {"person": 1.3},
    "pet": {"animal": 1.4},
    "wildlife": {"animal": 1.4},
    "food": {"food": 1.6, "object": 1.2},
    "product": {"object": 1.5, "food": 1.3, "salient": 1.3},
    "macro": {"salient": 1.5, "object": 1.2},
    "artwork": {"salient": 1.8, "object": 1.3},
    "document": {"salient": 1.5, "object": 1.3},
    "sports": {"person": 1.2},
    "street": {"person": 1.2, "vehicle": 1.2},
    "cityscape": {"vehicle": 1.2, "salient": 1.2},
    "landscape": {"salient": 1.2},
}


@dataclass(frozen=True)
class Weights:
    saliency: float = 0.35
    size: float = 0.20
    centrality: float = 0.10
    depth: float = 0.20  # ignored (and the rest renormalised) when depth is off
    face: float = 0.15
    faceless_person: float = 0.45  # prior multiplier: a person with no visible face is
    #                                often just hands/legs at the frame edge
    face_person: float = 1.25  # prior multiplier: a visible face is the strongest intent signal
    group_ratio: float = 0.6  # people scoring >= this fraction of the best join a group
    min_area: float = 0.002  # candidates smaller than this fraction of the image are dropped


@dataclass(eq=False)  # identity semantics: holds numpy arrays
class Candidate:
    label: str
    det_score: float
    box: np.ndarray  # x0, y0, x1, y1 (working pixels)
    faces: list[Face] = field(default_factory=list)
    score: float = 0.0
    features: dict[str, float] = field(default_factory=dict)

    @property
    def group(self) -> str:
        return label_group(self.label)


@dataclass(frozen=True)
class SubjectDecision:
    """Subject in *working* resolution; the API rescales it to the original image."""

    label: str
    box: np.ndarray
    focus: tuple[float, float]
    mask: np.ndarray  # bool, working resolution
    confidence: float
    reason: str
    members: list[Candidate]
    ranked: list[Candidate]  # every candidate, best first (for debugging / tuning)


# --------------------------------------------------------------------------- main entry


def choose_subject(
    shape: tuple[int, int],
    setting_scores: dict[str, float],
    detections: list[Detection],
    faces: list[Face],
    saliency: np.ndarray,
    depth: np.ndarray | None = None,
    refine_mask: Callable[[np.ndarray], np.ndarray] | None = None,
    weights: Weights = Weights(),
) -> SubjectDecision | None:
    """Pick the subject. ``refine_mask(box)`` may return a better HxW saliency map for
    that box; otherwise the global ``saliency`` map is used."""
    h, w = shape
    candidates = build_candidates(shape, detections, faces, saliency, weights)
    if not candidates:
        return None
    for c in candidates:
        score_candidate(c, shape, setting_scores, saliency, depth, weights)
    candidates.sort(key=lambda c: -c.score)

    best = candidates[0]
    members = [best]
    if best.group == "person" and best.faces:
        members += [
            c for c in candidates[1:]
            if c.group == "person" and c.faces and c.score >= weights.group_ratio * best.score
        ]
    box = _union([m.box for m in members])

    sal_map = refine_mask(box) if refine_mask is not None else saliency
    mask = subject_mask(sal_map, box)
    for m in members:  # faces are always part of the subject, even if saliency missed them
        for f in m.faces:
            mask[_slices(f.box, h, w)] = True

    focus, rule = focus_point(best, members, mask, depth)
    runner_up = next((c for c in candidates if c not in members), None)
    margin = 1.0 if runner_up is None else 1.0 - runner_up.score / max(best.score, 1e-6)
    confidence = float(np.clip(np.sqrt(best.det_score) * (0.5 + 0.5 * margin), 0.0, 1.0))

    top_setting = next(iter(setting_scores), "unknown")
    label = best.label if len(members) == 1 else f"group of {len(members)}"
    return SubjectDecision(
        label=label,
        box=box,
        focus=focus,
        mask=mask,
        confidence=confidence,
        reason=f"{top_setting} → {label} → {rule}",
        members=members,
        ranked=candidates,
    )


# --------------------------------------------------------------------------- candidates


def build_candidates(
    shape: tuple[int, int],
    detections: list[Detection],
    faces: list[Face],
    saliency: np.ndarray,
    weights: Weights,
) -> list[Candidate]:
    h, w = shape
    min_area = weights.min_area * h * w
    cands = [
        Candidate(d.label, d.score, d.box.astype(np.float32))
        for d in detections
        if _area(d.box) >= min_area
    ]

    # Each face goes to the tightest person box containing its centre; orphan faces
    # (person not detected) become a person candidate of their own.
    people = [c for c in cands if c.label == "person"]
    for f in faces:
        centre = (f.box[:2] + f.box[2:]) / 2
        owners = [p for p in people if _contains(p.box, centre)]
        if owners:
            min(owners, key=lambda p: _area(p.box)).faces.append(f)
        else:
            fw, fh = f.box[2] - f.box[0], f.box[3] - f.box[1]
            body = np.array([f.box[0] - fw, f.box[1] - 0.3 * fh, f.box[2] + fw, f.box[3] + 2.5 * fh])
            body = np.clip(body, 0, [w, h, w, h]).astype(np.float32)
            cands.append(Candidate("person", f.score, body, [f]))
            people.append(cands[-1])

    blob = salient_blob(saliency)
    if blob is not None and _area(blob[0]) >= min_area:
        cands.append(Candidate("salient region", blob[1], blob[0]))
    return cands


def salient_blob(saliency: np.ndarray, threshold: float = 0.5) -> tuple[np.ndarray, float] | None:
    """Bounding box + mean saliency of the largest salient connected component."""
    binary = (saliency >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh = stats[i, :4]
    score = float(saliency[labels == i].mean())
    return np.array([x, y, x + bw, y + bh], dtype=np.float32), score


def score_candidate(
    c: Candidate,
    shape: tuple[int, int],
    setting_scores: dict[str, float],
    saliency: np.ndarray,
    depth: np.ndarray | None,
    weights: Weights,
) -> None:
    h, w = shape
    sl = _slices(c.box, h, w)
    area_frac = _area(c.box) / (h * w)

    sal_in = saliency[sl]
    sal_total = float(saliency.sum()) + 1e-6
    feats = {
        # Mostly-salient box that also holds a good share of all saliency.
        "saliency": 0.5 * float(sal_in.mean()) + 0.5 * float(sal_in.sum()) / sal_total,
        # Bigger is better, saturating at ~36% of the frame.
        "size": float(min(1.0, np.sqrt(area_frac) / 0.6)),
        "centrality": _centrality(c.box, w, h),
        "face": float(min(1.0, np.sqrt(max((_area(f.box) for f in c.faces), default=0) / (h * w)) / 0.15)),
    }
    if depth is not None:
        # Median depth of the inner half of the box (the edges leak background).
        feats["depth"] = float(np.median(depth[_slices(_shrink(c.box, 0.5), h, w)]))

    ws = {k: getattr(weights, k) for k in feats}
    total_w = sum(ws.values())
    mix = sum(ws[k] * feats[k] for k in feats) / total_w

    prior = GROUP_PRIOR[c.group] * setting_multiplier(setting_scores, c.group)
    if c.group == "person":
        prior *= weights.face_person if c.faces else weights.faceless_person
    c.features = {**feats, "prior": prior}
    c.score = float(prior * np.sqrt(c.det_score) * mix)


def setting_multiplier(setting_scores: dict[str, float], group: str) -> float:
    return sum(p * SETTING_BOOST.get(s, {}).get(group, 1.0) for s, p in setting_scores.items()) or 1.0


# --------------------------------------------------------------------------- mask + focus


def subject_mask(saliency: np.ndarray, box: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Salient pixels inside ``box`` (largest component). Falls back to the ellipse
    inscribed in the box when saliency finds nothing convincing there."""
    h, w = saliency.shape
    sl = _slices(box, h, w)
    mask = np.zeros((h, w), dtype=bool)
    inner = (saliency[sl] >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inner, connectivity=8)
    if n > 1 and stats[1:, cv2.CC_STAT_AREA].max() >= 0.05 * inner.size:
        mask[sl] = labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return mask
    x0, y0, x1, y1 = (int(v) for v in np.round(box))
    ell = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(ell, ((x0 + x1) // 2, (y0 + y1) // 2), (max(1, (x1 - x0) // 2), max(1, (y1 - y0) // 2)), 0, 0, 360, 1, -1)
    return ell.astype(bool)


def focus_point(
    best: Candidate,
    members: list[Candidate],
    mask: np.ndarray,
    depth: np.ndarray | None,
) -> tuple[tuple[float, float], str]:
    faces = [f for m in members for f in m.faces]
    if faces:
        face = nearest_face(faces, depth)
        eye = nearest_eye(face)
        idx = f" (face {faces.index(face) + 1}/{len(faces)})" if len(faces) > 1 else ""
        return (float(eye[0]), float(eye[1])), f"nearest eye{idx}"
    if best.group == "animal":
        return deepest_point(mask, top_fraction=0.4), "head region (upper body, heuristic)"
    return deepest_point(mask), "deepest point inside silhouette"


def nearest_face(faces: list[Face], depth: np.ndarray | None) -> Face:
    """Nearest by depth when available, else the largest (= usually nearest) face."""
    if depth is not None:
        h, w = depth.shape
        return max(faces, key=lambda f: float(np.median(depth[_slices(f.box, h, w)])))
    return max(faces, key=lambda f: _area(f.box))


def nearest_eye(face: Face) -> np.ndarray:
    """When a head turns, the nose moves towards the far eye, so the eye with the larger
    horizontal distance to the nose is the one nearer to the camera."""
    d = np.abs(face.eyes[:, 0] - face.nose[0])
    return face.eyes[int(np.argmax(d))]


def deepest_point(mask: np.ndarray, top_fraction: float | None = None) -> tuple[float, float]:
    """Pixel farthest from the mask boundary (pole of inaccessibility). Unlike the
    centroid it always lies inside the silhouette, even for C/U-shaped subjects.
    ``top_fraction`` restricts the search to the upper part of the mask's extent."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        h, w = mask.shape
        return (w / 2, h / 2)
    region = mask
    if top_fraction is not None:
        cut = ys.min() + max(1, int((ys.max() - ys.min() + 1) * top_fraction))
        region = mask.copy()
        region[cut:] = False
    dist = cv2.distanceTransform(np.pad(region, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return (float(x), float(y))


# --------------------------------------------------------------------------- geometry


def _area(b: np.ndarray) -> float:
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


def _contains(b: np.ndarray, p: np.ndarray) -> bool:
    return bool(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3])


def _union(boxes: list[np.ndarray]) -> np.ndarray:
    s = np.stack(boxes)
    return np.array([s[:, 0].min(), s[:, 1].min(), s[:, 2].max(), s[:, 3].max()], dtype=np.float32)


def _shrink(b: np.ndarray, factor: float) -> np.ndarray:
    c = (b[:2] + b[2:]) / 2
    half = (b[2:] - b[:2]) * factor / 2
    return np.concatenate([c - half, c + half])


def _slices(b: np.ndarray, h: int, w: int) -> tuple[slice, slice]:
    x0, y0 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
    x1, y1 = min(w, max(x0 + 1, int(np.ceil(b[2])))), min(h, max(y0 + 1, int(np.ceil(b[3]))))
    return slice(y0, y1), slice(x0, x1)


def _centrality(b: np.ndarray, w: int, h: int) -> float:
    cx, cy = (b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h
    return float(1.0 - min(1.0, np.hypot(cx - 0.5, cy - 0.5) / np.hypot(0.5, 0.5)))
