import numpy as np
import pytest

from bonq_vision.evaluate import average_precision, iou_matrix, match


def test_iou():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


def test_match_greedy_by_score():
    gt = np.array([[0, 0, 10, 10]], float)
    pred = np.array([[1, 0, 11, 10], [0, 0, 10, 10]], float)
    tp, iou = match(pred, np.array([0.9, 0.5]), gt, 0.5)
    assert tp.tolist() == [True, False]  # higher score claims the GT first; the duplicate is a FP
    assert iou[0] == pytest.approx(90 / 110)


def test_ap_perfect_and_half():
    assert average_precision(np.array([0.9, 0.8]), np.array([True, True]), 2) == pytest.approx(1.0)
    # one TP ranked first, one GT never found: precision 1 up to recall 0.5 -> AP ~ 0.5
    assert average_precision(np.array([0.9]), np.array([True]), 2) == pytest.approx(51 / 101)
    # FP ranked above the TP: precision 0.5 at recall 1
    assert average_precision(np.array([0.9, 0.8]), np.array([False, True]), 1) == pytest.approx(0.5)
