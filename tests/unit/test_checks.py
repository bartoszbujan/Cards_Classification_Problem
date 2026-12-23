import numpy as np
import pytest

from cardvision.pipeline.checks import (
    WARN_EDGE,
    WARN_OVERLAP,
    CheckConfig,
    layout_warnings,
    overlap_fractions,
    touches_edge,
)


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


@pytest.mark.parametrize("bbox, expected", [
    ((0, 50, 60, 140), True), ((50, 0, 90, 60), True), ((940, 50, 1000, 140), True),
    ((50, 440, 90, 500), True), ((1, 50, 60, 140), True), ((10, 10, 990, 490), False)])
def test_touches_edge(bbox, expected):
    assert touches_edge(bbox, (1000, 500), 0.002) is expected


def test_overlap_is_relative_to_smaller_card():
    big, small, apart = _rect(0, 0, 100, 100), _rect(90, 0, 110, 50), _rect(200, 0, 300, 100)
    assert overlap_fractions([big, small, apart]) == pytest.approx([0.5, 0.5, 0])
    # kolejność wierzchołków nie ma znaczenia
    assert overlap_fractions([big[::-1], small]) == pytest.approx([0.5, 0.5])
    assert overlap_fractions([small, small]) == pytest.approx([1, 1])


def test_overlap_skips_cards_without_corners():
    assert overlap_fractions([_rect(0, 0, 100, 100), None]) == [0, 0]
    assert overlap_fractions([]) == []


def test_layout_warnings():
    outlines = [_rect(0, 10, 100, 110), _rect(80, 10, 180, 110), _rect(300, 10, 400, 110)]
    bboxes = [(*o.min(axis=0), *o.max(axis=0)) for o in outlines]
    assert layout_warnings(bboxes, outlines, (1000, 500), CheckConfig()) == [
        (WARN_EDGE, WARN_OVERLAP), (WARN_OVERLAP,), ()]


@pytest.mark.parametrize("kwargs", [{"edge_margin": -1}, {"edge_margin": 0.5},
                                    {"max_overlap": 1.1}])
def test_bad_config(kwargs):
    with pytest.raises(ValueError):
        CheckConfig(**kwargs)
