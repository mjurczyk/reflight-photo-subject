"""Lightweight photo analysis: (a) setting, (b) parts, (c) subject bbox + focus point.

from reflight_subject import analyze
r = analyze("photo.jpg")
r.setting.label, r.parts, r.subject.bbox, r.subject.focus_point
"""

from .api import ALL_STEPS, Analyzer, analyze
from .subject import Weights
from .types import Part, Result, Setting, Subject

__all__ = [
    "ALL_STEPS",
    "Analyzer",
    "Part",
    "Result",
    "Setting",
    "Subject",
    "Weights",
    "analyze",
]
__version__ = "0.1.0"
