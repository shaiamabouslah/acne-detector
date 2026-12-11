import numpy as np
import pytest
from PIL import Image

import models


def test_all_concerns_includes_wired_detector_classes():
    assert set(models.ALL_CONCERNS) == {
        "acne", "dark_spots", "wrinkles", "blackhead", "whitehead",
        "eye_bag", "dark_circle", "pores_dilates", "rougeurs_sensibilite",
    }


def test_pore_and_redness_are_mapped_to_canon_ids():
    assert models.DETECTOR_TO_CANON["pore"] == "pores_dilates"
    assert models.DETECTOR_TO_CANON["redness"] == "rougeurs_sensibilite"


def test_weak_detector_concerns_tagged_experimental():
    assert models.CANON_STATUS["pores_dilates"] == "experimental"
    assert models.CANON_STATUS["rougeurs_sensibilite"] == "experimental"


def test_supported_concerns_keep_their_classifier_tier():
    assert models.CANON_STATUS["acne"] == "supported"
    assert models.CANON_STATUS["blackhead"] == "experimental"


def test_iou_identical_boxes_is_one():
    box = np.array([[0.0, 0.0, 10.0, 10.0]])
    assert models._iou(box, box)[0, 0] == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    a = np.array([[0.0, 0.0, 1.0, 1.0]])
    b = np.array([[5.0, 5.0, 6.0, 6.0]])
    assert models._iou(a, b)[0, 0] == 0.0


def test_nms_drops_overlapping_lower_score_box():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]])
    scores = np.array([0.9, 0.5])
    keep = models._nms(boxes, scores, thr=0.3)
    assert keep == [0]


def test_nms_keeps_non_overlapping_boxes():
    boxes = np.array([[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]])
    scores = np.array([0.9, 0.8])
    keep = models._nms(boxes, scores, thr=0.3)
    assert set(keep) == {0, 1}


def test_remap_box_crop_unit_square_matches_crop_rect_in_original():
    W, H, ox, oy, cw, ch = 1000, 1600, 120, 340, 600, 600
    mapped = models._remap_box([0, 0, 1, 1], ox, oy, cw, ch, W, H)
    assert mapped == [ox / W, oy / H, (ox + cw) / W, (oy + ch) / H]


def test_remap_box_identity_when_crop_is_full_image():
    box = [0.1, 0.2, 0.6, 0.8]
    assert models._remap_box(box, 0, 0, 500, 400, 500, 400) == box


def test_crop_to_face_falls_back_to_full_image_without_face_model(monkeypatch):
    monkeypatch.setattr(models, "_face_detector", None)
    monkeypatch.setattr(models, "FACE_DETECTOR_MODEL", models.MODELS_DIR / "does_not_exist.tflite")
    im = Image.new("RGB", (300, 200), (128, 128, 128))
    crop, ox, oy, cw, ch = models._crop_to_face(im)
    assert (ox, oy, cw, ch) == (0, 0, 300, 200)
    assert crop.size == (300, 200)
