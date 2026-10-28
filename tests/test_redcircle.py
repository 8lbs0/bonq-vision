import math

import pytest

from bonq_vision.redcircle import CANDIDATE, CONFIRMED, RedCircleDetector
from bonq_vision.synth import scene, target_px_at

HFOV = 102.0  # Camera Module 3 Wide


def _near(d, tx, ty, target_px):
    cx, cy = d.center
    return math.hypot(cx - tx, cy - ty) < max(2, target_px * 0.05)


def _assert_single_hit(dets, tx, ty, target_px):
    """Exactly one confirmed detection, on the target, ranked first. Smaller red distractors may
    still appear as candidates - that's correct, they're too small to rule out."""
    confirmed = [d for d in dets if d.class_id == CONFIRMED]
    assert len(confirmed) == 1, [d.as_dict() for d in dets]
    assert dets[0] is confirmed[0] and _near(dets[0], tx, ty, target_px)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("target_px", [30, 80, 160])
def test_shape_alone_rejects_decoys_and_distractors(seed, target_px):
    """No altitude known: colour + shape must pick the target over black decoys and red square/ring/bar."""
    img, (tx, ty) = scene(target_px=target_px, seed=seed)
    _assert_single_hit(RedCircleDetector()(img), tx, ty, target_px)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("altitude", [10, 25, 35])
def test_confirmed_at_altitude(seed, altitude):
    px = target_px_at(altitude, HFOV, 1280)  # 52, 21, 15 px
    img, (tx, ty) = scene(target_px=px, seed=seed)
    _assert_single_hit(RedCircleDetector(hfov_deg=HFOV)(img), tx, ty, px)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("altitude", [45, 60, 80])
def test_far_away_is_a_candidate_never_a_false_confirm(seed, altitude):
    """6-12 px: too small to judge shape. Target must show up (as a candidate to go investigate),
    distractors may too, but nothing may be *confirmed* and black decoys never appear."""
    px = target_px_at(altitude, HFOV, 1280)
    img, (tx, ty) = scene(target_px=px, seed=seed)
    dets = RedCircleDetector(hfov_deg=HFOV)(img)
    assert all(d.class_id == CANDIDATE for d in dets), [d.as_dict() for d in dets]
    assert any(_near(d, tx, ty, px) for d in dets)
    assert len(dets) <= 4  # target + red square/ring/bar at most; 6 black decoys never show


@pytest.mark.parametrize("tilt", [0.9, 0.7, 0.5])
def test_oblique_view_still_detected(tilt):
    img, _ = scene(target_px=80, tilt=tilt, seed=1)
    assert len(RedCircleDetector()(img)) == 1


def test_no_red_target_gives_nothing():
    img, _ = scene(target_px=60, seed=3, distractors=False)
    img[:, :, 2] = img[:, :, 1]  # kill the red channel: the target turns dark like the decoys
    assert RedCircleDetector()(img) == []


def test_range_and_bearing():
    alt = 25.0
    img, (tx, ty) = scene(target_px=target_px_at(alt, HFOV, 1280), seed=4)
    d = RedCircleDetector(diameter_m=1.0, hfov_deg=HFOV)(img)[0]
    assert d.info["range_m"] == pytest.approx(alt, rel=0.1)
    f = 640 / math.tan(math.radians(HFOV / 2))
    assert d.info["bearing_deg"][0] == pytest.approx(math.degrees(math.atan((tx - 640) / f)), abs=0.3)


def test_altitude_gate_drops_wrong_size():
    """At 35 m a 1 m circle is ~15 px; a 60 px red circle must be something bigger (a roof, a tarp)."""
    img, _ = scene(target_px=60, seed=5, distractors=False)
    assert RedCircleDetector(hfov_deg=HFOV, altitude_m=35)(img) == []
    assert len(RedCircleDetector(hfov_deg=HFOV, altitude_m=9)(img)) == 1


def test_fragments_of_a_big_red_object_are_ignored():
    """A red box with white print breaks into many small red pieces; none may be reported."""
    import cv2

    img, _ = scene(target_px=40, seed=6, decoys=0, distractors=False)
    img[:] = (70, 110, 80)
    cv2.rectangle(img, (300, 200), (700, 500), (30, 30, 200), -1)
    for k in range(0, 400, 23):  # white line art
        cv2.line(img, (300 + k, 200), (300 + (k * 7) % 400, 500), (240, 240, 240), 3)
        cv2.line(img, (300, 200 + k % 300), (700, 200 + (k * 3) % 300), (240, 240, 240), 2)
    assert RedCircleDetector()(img) == []


@pytest.mark.parametrize("seed", range(4))
def test_partly_occluded_target_still_confirmed(seed):
    """Fingers / a strap / glare cutting into ~20-25% of the rim must not lose the target."""
    import cv2

    img, (tx, ty) = scene(target_px=90, seed=seed)
    r = 45
    for k in range(3):  # three finger-like bars over the top-right of the rim
        x = int(tx + r * 0.1 + k * 14)
        cv2.rectangle(img, (x, int(ty - r - 10)), (x + 9, int(ty - r * 0.55)), (150, 170, 200), -1)
    _assert_single_hit(RedCircleDetector()(img), tx, ty, 90)
