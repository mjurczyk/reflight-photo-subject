import numpy as np
import pytest

from reflight_subject.models import Detection, Face
from reflight_subject.subject import (
    choose_subject,
    deepest_point,
    nearest_eye,
    setting_multiplier,
    subject_mask,
)

H, W = 200, 300


def _face(x0, y0, x1, y1, eyes, nose, score=0.9):
    return Face(score, np.array([x0, y0, x1, y1], np.float32), np.array(eyes, np.float32), np.array(nose, np.float32))


def test_deepest_point_stays_inside_c_shape():
    mask = np.zeros((100, 100), bool)
    mask[10:90, 10:30] = True  # vertical bar
    mask[10:30, 10:90] = True  # top arm
    mask[70:90, 10:90] = True  # bottom arm
    ys, xs = np.nonzero(mask)
    assert not mask[int(ys.mean()), int(xs.mean())]  # the centroid falls in the gap...
    x, y = deepest_point(mask)
    assert mask[int(y), int(x)]  # ...the deepest point never does


def test_deepest_point_top_fraction_targets_upper_part():
    mask = np.zeros((100, 50), bool)
    mask[10:90, 10:40] = True
    _, y = deepest_point(mask, top_fraction=0.4)
    assert 10 <= y < 10 + 0.4 * 80


def test_nearest_eye_is_the_one_farther_from_the_nose():
    # Head turned to image-left: nose shifted left, so the image-right eye is nearer.
    face = _face(0, 0, 100, 100, eyes=[[35, 40], [75, 40]], nose=[40, 60])
    assert tuple(nearest_eye(face)) == (75, 40)


def test_setting_multiplier_is_probability_weighted():
    assert setting_multiplier({"pet": 1.0}, "animal") == pytest.approx(1.4)
    assert setting_multiplier({"pet": 0.5, "landscape": 0.5}, "animal") == pytest.approx(1.2)
    assert setting_multiplier({"pet": 1.0}, "object") == pytest.approx(1.0)


def test_subject_mask_falls_back_to_ellipse_without_saliency():
    mask = subject_mask(np.zeros((H, W), np.float32), np.array([100, 50, 200, 150], np.float32))
    assert mask[100, 150] and not mask[50, 100]  # centre in, box corner out


def _saliency_with_blob(box):
    sal = np.zeros((H, W), np.float32)
    x0, y0, x1, y1 = box
    sal[y0:y1, x0:x1] = 1.0
    return sal


def test_person_with_face_beats_salient_object_and_focuses_on_eye():
    person = Detection("person", 0.9, np.array([180, 20, 280, 200], np.float32))
    vase = Detection("vase", 0.9, np.array([20, 60, 120, 180], np.float32))
    face = _face(205, 30, 255, 80, eyes=[[220, 50], [242, 50]], nose=[224, 62])
    d = choose_subject((H, W), {"portrait": 1.0}, [person, vase], [face], _saliency_with_blob((20, 60, 120, 180)))
    assert d.label == "person"
    assert d.focus == (242.0, 50.0)
    assert d.mask[int(d.focus[1]), int(d.focus[0])]


def test_faceless_person_loses_to_product():
    hand = Detection("person", 0.9, np.array([100, 120, 220, 200], np.float32))
    bottle = Detection("bottle", 0.9, np.array([120, 30, 200, 150], np.float32))
    d = choose_subject((H, W), {"product": 1.0}, [hand, bottle], [], _saliency_with_blob((120, 30, 200, 150)))
    assert d.label == "bottle"
    x, y = d.focus
    assert 120 <= x <= 200 and 30 <= y <= 150


def test_similar_people_form_a_group():
    a = Detection("person", 0.9, np.array([20, 20, 140, 200], np.float32))
    b = Detection("person", 0.9, np.array([160, 20, 280, 200], np.float32))
    faces = [
        _face(50, 30, 100, 80, eyes=[[65, 50], [85, 50]], nose=[75, 62]),
        _face(190, 30, 250, 90, eyes=[[205, 55], [235, 55]], nose=[220, 68]),
    ]
    sal = _saliency_with_blob((20, 20, 280, 200))
    d = choose_subject((H, W), {"group": 1.0}, [a, b], faces, sal)
    assert d.label == "group of 2"
    assert tuple(d.box) == (20, 20, 280, 200)
    assert 190 <= d.focus[0] <= 250  # larger face wins without depth


def test_no_candidates_returns_none():
    assert choose_subject((H, W), {"landscape": 1.0}, [], [], np.zeros((H, W), np.float32)) is None
