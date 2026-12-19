"""Thin wrappers around each ONNX model: preprocessing in, plain numpy out.

Every wrapper takes an RGB uint8 HxWx3 array in *working* resolution and returns
results in that same pixel space. Sessions are created lazily on first call.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import cv2
import numpy as np
from PIL import Image

from .image import IMAGENET_MEAN, IMAGENET_STD, resize, to_nchw
from .labels import COCO_LABELS
from .runtime import create_session, model_path


class _Lazy:
    """Creates its ONNX session on first use, so unused steps cost nothing."""

    model_name: str

    def __init__(self, model_dir=None, threads=None, providers=None):
        self._model_dir, self._threads, self._providers = model_dir, threads, providers
        self._session = None

    @property
    def session(self):
        if self._session is None:
            self._session = create_session(
                model_path(self.model_name, self._model_dir), self._threads, self._providers
            )
        return self._session


# --------------------------------------------------------------------------- (a)


class SettingClassifier(_Lazy):
    """MobileCLIP-S0 image encoder + precomputed label text embeddings (zero-shot)."""

    model_name = "clip_vision"
    size = 256
    logit_scale = 100.0  # CLIP's learned temperature

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        data = np.load(resources.files("reflight_subject") / "data" / "label_embeddings.npz")
        self.setting_names = [str(n) for n in data["setting_names"]]
        self.setting_embeds = data["setting"]
        self.env_names = [str(n) for n in data["environment_names"]]
        self.env_embeds = data["environment"]

    def __call__(self, rgb: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
        emb = self.session.run(None, {"pixel_values": self._preprocess(rgb)})[0][0]
        emb = emb / np.linalg.norm(emb)
        return (
            _softmax_dict(self.setting_names, self.logit_scale * self.setting_embeds @ emb),
            _softmax_dict(self.env_names, self.logit_scale * self.env_embeds @ emb),
        )

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        # Resize shortest edge to 256, centre-crop 256x256, scale to [0,1] (no mean/std).
        h, w = rgb.shape[:2]
        s = self.size / min(h, w)
        nw, nh = max(self.size, round(w * s)), max(self.size, round(h * s))
        img = resize(rgb, (nw, nh), Image.BICUBIC)
        x0, y0 = (nw - self.size) // 2, (nh - self.size) // 2
        return to_nchw(img[y0 : y0 + self.size, x0 : x0 + self.size])


def _softmax_dict(names: list[str], logits: np.ndarray) -> dict[str, float]:
    p = np.exp(logits - logits.max())
    p /= p.sum()
    order = np.argsort(-p)
    return {names[i]: float(p[i]) for i in order}


# --------------------------------------------------------------------------- (b)


# eq=False: compare by identity; field-wise == on numpy arrays is ambiguous.
@dataclass(frozen=True, eq=False)
class Detection:
    label: str
    score: float
    box: np.ndarray  # x0, y0, x1, y1 (working pixels)


class ObjectDetector(_Lazy):
    """D-FINE small (COCO-80). DETR-style set prediction, so no NMS is required;
    a light same-class NMS still removes the occasional duplicate query."""

    model_name = "detector"

    def __init__(self, *args, input_size: int = 640, threshold: float = 0.45, **kwargs):
        super().__init__(*args, **kwargs)
        self.input_size, self.threshold = input_size, threshold

    def __call__(self, rgb: np.ndarray) -> list[Detection]:
        h, w = rgb.shape[:2]
        x = to_nchw(resize(rgb, (self.input_size, self.input_size)))
        logits, boxes = self.session.run(None, {"pixel_values": x})
        probs = 1.0 / (1.0 + np.exp(-logits[0]))  # 300 x 80, sigmoid (focal-loss head)
        cls = probs.argmax(1)
        score = probs[np.arange(len(cls)), cls]
        keep = score >= self.threshold
        cxcywh = boxes[0][keep] * np.array([w, h, w, h], dtype=np.float32)
        xyxy = np.concatenate([cxcywh[:, :2] - cxcywh[:, 2:] / 2, cxcywh[:, :2] + cxcywh[:, 2:] / 2], 1)
        xyxy = np.clip(xyxy, 0, [w, h, w, h])
        dets = [
            Detection(COCO_LABELS[c], float(s), b)
            for c, s, b in zip(cls[keep], score[keep], xyxy)
        ]
        return _nms(sorted(dets, key=lambda d: -d.score), iou_threshold=0.7)


def _nms(dets: list[Detection], iou_threshold: float) -> list[Detection]:
    kept: list[Detection] = []
    for d in dets:
        if all(k.label != d.label or box_iou(k.box, d.box) < iou_threshold for k in kept):
            kept.append(d)
    return kept


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass(frozen=True, eq=False)
class Face:
    score: float
    box: np.ndarray  # x0, y0, x1, y1
    eyes: np.ndarray  # 2x2: subject's right eye (image-left), subject's left eye
    nose: np.ndarray  # (x, y)


class FaceDetector:
    """YuNet (OpenCV Zoo, 0.2 MB). Runs through cv2.dnn, which decodes the anchors
    and landmarks for us."""

    def __init__(self, model_dir=None, threshold: float = 0.7, max_side: int = 960, **_):
        self._model_dir, self.threshold, self.max_side = model_dir, threshold, max_side
        self._det = None

    def __call__(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        img = cv2.resize(rgb, (round(w * s), round(h * s))) if s < 1 else rgb
        ih, iw = img.shape[:2]
        if self._det is None:
            self._det = cv2.FaceDetectorYN.create(
                model_path("faces", self._model_dir), "", (iw, ih), self.threshold, 0.3, 5000
            )
        self._det.setInputSize((iw, ih))
        _, rows = self._det.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        faces = []
        for r in rows if rows is not None else []:
            xy = r[:14] / s  # 14 coordinates back to working resolution; r[14] is the score
            x, y, fw, fh = xy[:4]
            faces.append(
                Face(
                    score=float(r[14]),
                    box=np.array([x, y, x + fw, y + fh], dtype=np.float32),
                    eyes=xy[4:8].reshape(2, 2).astype(np.float32),
                    nose=xy[8:10].astype(np.float32),
                )
            )
        return sorted(faces, key=lambda f: -f.score)


# --------------------------------------------------------------------------- (c)


class SaliencyModel(_Lazy):
    """U^2-Net-p (4.6 MB): class-agnostic 'what stands out' map in [0, 1]."""

    model_name = "saliency"
    size = 320

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        img = resize(rgb, (self.size, self.size), Image.LANCZOS).astype(np.float32)
        img = img / max(float(img.max()), 1e-6)  # same normalisation as the reference impl
        x = np.ascontiguousarray(((img - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None])
        pred = self.session.run(None, {"input.1": x.astype(np.float32)})[0][0, 0]
        pred = (pred - pred.min()) / max(float(pred.max() - pred.min()), 1e-6)
        return cv2.resize(pred, (w, h), interpolation=cv2.INTER_LINEAR)


class DepthModel(_Lazy):
    """Depth Anything V2 Small (int8). Output is relative *inverse* depth normalised
    to [0, 1]: 1 = nearest to the camera."""

    model_name = "depth"

    def __init__(self, *args, max_side: int = 266, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_side = max_side  # multiple of 14; small on purpose, we only need coarse depth

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        s = self.max_side / max(h, w)
        nw, nh = (max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14))
        x = to_nchw(resize(rgb, (nw, nh), Image.BICUBIC), IMAGENET_MEAN, IMAGENET_STD)
        d = self.session.run(None, {"pixel_values": x})[0][0]
        d = (d - d.min()) / max(float(d.max() - d.min()), 1e-6)
        return cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
