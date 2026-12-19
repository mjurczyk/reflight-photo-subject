"""Public entry points: ``Analyzer`` (keeps models loaded) and ``analyze`` (one-shot)."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterable

import cv2
import numpy as np

from .image import ImageInput, load_working
from .models import (
    DepthModel,
    FaceDetector,
    ObjectDetector,
    SaliencyModel,
    SettingClassifier,
)
from .subject import Weights, choose_subject
from .types import Part, Result, Setting, Subject

ALL_STEPS = frozenset({"setting", "parts", "subject"})


class Analyzer:
    """Reusable analyzer. Models load lazily on first use and stay in memory.

    Args:
        use_depth: add Depth Anything V2 Small (+27 MB, ~60 ms) so nearer subjects win.
        max_side: working resolution; inputs are downscaled so the long side fits.
        refine_mask: re-run saliency on the subject crop for a sharper silhouette
            (+1 saliency pass, ~200 ms on an M1 CPU; off by default).
        model_dir: folder prepared by ``reflight-subject download --model-dir`` (offline).
        threads: ONNX Runtime intra-op threads (default: runtime decides).
        providers: ONNX Runtime execution providers (default: CPU).
    """

    def __init__(
        self,
        *,
        use_depth: bool = True,
        max_side: int = 1024,
        refine_mask: bool = False,
        model_dir: str | os.PathLike | None = None,
        threads: int | None = None,
        providers: list[str] | None = None,
        weights: Weights = Weights(),
    ):
        kw = dict(model_dir=model_dir, threads=threads, providers=providers)
        self.setting_model = SettingClassifier(**kw)
        self.detector = ObjectDetector(**kw)
        self.faces = FaceDetector(model_dir=model_dir)
        self.saliency = SaliencyModel(**kw)
        self.depth = DepthModel(**kw) if use_depth else None
        self.max_side, self.refine, self.weights = max_side, refine_mask, weights
        self._lock = threading.Lock()  # ORT sessions are thread-safe; lazy init is not

    def __call__(self, image: ImageInput, steps: Iterable[str] = ALL_STEPS) -> Result:
        return self.analyze(image, steps)

    def analyze(self, image: ImageInput, steps: Iterable[str] = ALL_STEPS) -> Result:
        steps = frozenset(steps)
        if unknown := steps - ALL_STEPS:
            raise ValueError(
                f"unknown steps {sorted(unknown)}; choose from {sorted(ALL_STEPS)}"
            )
        with self._lock:
            return self._analyze(image, steps)

    def _analyze(self, image: ImageInput, steps: frozenset[str]) -> Result:
        timings: dict[str, float] = {}

        def timed(name, fn, *args):
            t = time.perf_counter()
            out = fn(*args)
            timings[name] = (time.perf_counter() - t) * 1000
            return out

        rgb, (W, H) = timed("load", load_working, image, self.max_side)
        inv = (W / rgb.shape[1], H / rgb.shape[0])  # working -> original, per axis

        need_setting = bool(steps & {"setting", "subject"})  # (c) uses (a) as a prior
        need_parts = bool(steps & {"parts", "subject"})
        setting_scores = env_scores = None
        if need_setting:
            setting_scores, env_scores = timed("setting", self.setting_model, rgb)
        dets = timed("detect", self.detector, rgb) if need_parts else []
        faces = timed("faces", self.faces, rgb) if need_parts else []

        subject = None
        if "subject" in steps:
            sal = timed("saliency", self.saliency, rgb)
            depth = timed("depth", self.depth, rgb) if self.depth is not None else None
            refine = (
                (lambda box: self._crop_saliency(rgb, sal, box))
                if self.refine
                else None
            )
            decision = timed(
                "subject",
                choose_subject,
                rgb.shape[:2],
                setting_scores,
                dets,
                faces,
                sal,
                depth,
                refine,
                self.weights,
            )
            if decision is not None:
                mask = decision.mask
                if mask.shape != (H, W):
                    mask = cv2.resize(
                        mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
                    ).astype(bool)
                subject = Subject(
                    label=decision.label,
                    bbox=_scale_box(decision.box, inv, W, H),
                    focus_point=(
                        min(W - 1.0, decision.focus[0] * inv[0]),
                        min(H - 1.0, decision.focus[1] * inv[1]),
                    ),
                    confidence=decision.confidence,
                    reason=decision.reason,
                    mask=mask,
                    members=(
                        tuple(
                            Part(m.label, m.det_score, _scale_box(m.box, inv, W, H))
                            for m in decision.members
                        )
                        if len(decision.members) > 1
                        else ()
                    ),
                )

        setting = None
        if "setting" in steps:
            label, conf = next(iter(setting_scores.items()))
            env, env_conf = next(iter(env_scores.items()))
            setting = Setting(label, conf, env, env_conf, setting_scores)

        parts: list[Part] = []
        if "parts" in steps:
            parts = [Part(d.label, d.score, _scale_box(d.box, inv, W, H)) for d in dets]
            parts += [
                Part("face", f.score, _scale_box(f.box, inv, W, H)) for f in faces
            ]
            parts.sort(key=lambda p: -p.score)

        timings["total"] = sum(timings.values())
        return Result((W, H), setting, parts, subject, timings)

    def _crop_saliency(
        self, rgb: np.ndarray, global_sal: np.ndarray, box: np.ndarray
    ) -> np.ndarray:
        """Saliency recomputed on the (padded) subject crop: U²-Net works at 320 px, so a
        crop gives a much sharper silhouette for subjects that don't fill the frame."""
        h, w = rgb.shape[:2]
        bw, bh = box[2] - box[0], box[3] - box[1]
        if bw * bh > 0.6 * w * h:  # already fills the frame: the global map is as good
            return global_sal
        pad = 0.1 * max(bw, bh)
        x0, y0 = int(max(0, box[0] - pad)), int(max(0, box[1] - pad))
        x1, y1 = int(min(w, box[2] + pad)), int(min(h, box[3] + pad))
        out = np.zeros_like(global_sal)
        out[y0:y1, x0:x1] = self.saliency(rgb[y0:y1, x0:x1])
        return out


def _scale_box(
    b: np.ndarray, inv: tuple[float, float], W: int, H: int
) -> tuple[float, float, float, float]:
    x0, x1 = float(b[0]) * inv[0], float(b[2]) * inv[0]
    y0, y1 = float(b[1]) * inv[1], float(b[3]) * inv[1]
    return (max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1))


_default: Analyzer | None = None
_default_lock = threading.Lock()


def analyze(image: ImageInput, steps: Iterable[str] = ALL_STEPS) -> Result:
    """One call, three outputs. Uses a shared default ``Analyzer``; create your own to
    change options (e.g. ``Analyzer(use_depth=False)``)."""
    global _default
    with _default_lock:
        if _default is None:
            _default = Analyzer()
    return _default.analyze(image, steps)
