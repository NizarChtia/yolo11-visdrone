"""Pré et post-traitement du détecteur ONNX (letterbox, décodage, NMS)."""

from pathlib import Path

import numpy as np
import pytest

from onnx_detector import Letterbox, decode, letterbox, nms

MODEL = Path(__file__).resolve().parents[1] / "docs" / "models" / "n960.onnx"


def test_letterbox_shape_and_padding():
    img = np.zeros((500, 1000, 3), dtype=np.uint8)  # image paysage 2:1
    t, lb = letterbox(img, 960)
    assert t.shape == (1, 3, 960, 960) and t.dtype == np.float32
    assert lb.scale == pytest.approx(0.96) and lb.pad_x == 0 and lb.pad_y == 240
    assert t[0, 0, 0, 0] == pytest.approx(114 / 255)    # bande grise en haut
    assert t[0, 0, 480, 480] == 0.0                       # image au centre


def test_nms_is_per_class():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])
    classes = np.array([0, 0, 1])
    keep = nms(boxes, scores, classes, iou_thr=0.5)
    assert keep.tolist() == [0, 2]  # le doublon de la classe 0 disparaît, la classe 1 reste


def test_decode_maps_back_to_original_pixels():
    n, c = 3, 10
    out = np.zeros((1, 4 + c, n), dtype=np.float32)
    out[0, :4, 0] = [480, 480, 96, 48]   # boîte au centre du carré 960
    out[0, 4 + 3, 0] = 0.9               # classe 3 (car)
    out[0, 4 + 1, 1] = 0.1               # sous le seuil
    lb = Letterbox(scale=0.96, pad_x=0, pad_y=240)
    d = decode(out, lb, (1000, 500), conf=0.25)
    assert d["classes"].tolist() == [3]
    np.testing.assert_allclose(d["boxes"][0], [450, 225, 550, 275], atol=1e-3)


@pytest.mark.skipif(not MODEL.exists(), reason="modèle ONNX absent")
def test_model_runs_end_to_end():
    from onnx_detector import ONNXDetector

    det = ONNXDetector(MODEL)
    assert det.size == 960 and len(det.names) == 10
    out = det.raw(np.zeros((1, 3, 960, 960), dtype=np.float32))
    assert out.shape == (1, 14, 18900)
    d = det(np.full((300, 400, 3), 120, dtype=np.uint8))
    assert set(d) == {"boxes", "scores", "classes"}
