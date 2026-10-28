import numpy as np

from bonq_vision.detector import decode, letterbox


def test_letterbox_pads_to_square():
    img = np.zeros((720, 1280, 3), np.uint8)
    out, r, (left, top) = letterbox(img, (640, 640))
    assert out.shape == (640, 640, 3)
    assert r == 0.5 and left == 0 and top == 140


def test_decode_maps_back_to_original_pixels_and_suppresses_duplicates():
    nc, anchors = 3, 10
    raw = np.zeros((1, 4 + nc, anchors), np.float32)
    # Two overlapping class-1 boxes and one class-2 box, in letterboxed 640x640 coordinates.
    raw[0, :4, 0] = [320, 320, 100, 50]
    raw[0, 4 + 1, 0] = 0.9
    raw[0, :4, 1] = [322, 321, 100, 50]
    raw[0, 4 + 1, 1] = 0.8
    raw[0, :4, 2] = [100, 200, 40, 40]
    raw[0, 4 + 2, 2] = 0.6
    dets = decode(raw, conf=0.25, iou=0.45, ratio=0.5, pad=(0, 140), orig_shape=(720, 1280))
    assert len(dets) == 2
    x1, y1, x2, y2, score, cls = dets[0]
    assert cls == 1 and abs(score - 0.9) < 1e-6
    assert np.allclose([x1, y1, x2, y2], [540, 310, 740, 410])
    assert dets[1][5] == 2


def test_decode_empty():
    raw = np.zeros((1, 84, 8400), np.float32)
    assert decode(raw, 0.25, 0.45, 1.0, (0, 0), (640, 640)) == []
