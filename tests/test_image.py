import numpy as np
from PIL import Image

from reflight_subject.image import load_working


def test_exif_rotation_swaps_reported_size(tmp_path):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90° CW on display
    Image.new("RGB", (400, 200), "red").save(path, exif=exif)
    rgb, (w, h) = load_working(path, max_side=100)
    assert (w, h) == (200, 400)
    assert rgb.shape[:2] == (100, 50)


def test_numpy_input_is_downscaled_but_reports_original_size():
    rgb, size = load_working(np.zeros((300, 600, 3), np.uint8), max_side=200)
    assert size == (600, 300)
    assert rgb.shape[:2] == (100, 200)
