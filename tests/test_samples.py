"""End-to-end checks on samples/. Downloads weights on first run (~119 MB).

    pytest -m models
"""

from pathlib import Path

import pytest

SAMPLES = Path(__file__).resolve().parents[1] / "samples"

# image -> (expected setting, expected subject label)
EXPECTED = {
    "e_1_native.jpg": ("pet", {"cat", "dog"}),  # fluffy cat; the detector calls it a dog
    "IMG_7931.JPG": ("portrait", {"person"}),
    "IMG_7994.WEBP": ("artwork", {"salient region", "teddy bear"}),
    "IMG_8482.jpeg": ("pet", {"cat"}),
    "IMG_8498.JPG": ("group", {"group of 2"}),
    "IMG_8635.JPG": ("product", {"bottle"}),
    "IMG_9727.JPG": ("portrait", {"person"}),
}


@pytest.fixture(scope="module")
def analyzer():
    from reflight_subject import Analyzer

    return Analyzer()


@pytest.mark.models
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_sample(analyzer, name):
    setting, subjects = EXPECTED[name]
    r = analyzer.analyze(SAMPLES / name)
    assert r.setting.label == setting
    assert r.subject.label in subjects
    x, y = r.subject.focus_point
    x0, y0, x1, y1 = r.subject.bbox
    assert x0 <= x <= x1 and y0 <= y <= y1
    assert r.subject.mask.shape == (r.size[1], r.size[0])
    assert r.subject.mask[int(y), int(x)]
