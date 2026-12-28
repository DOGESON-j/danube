import math
import numpy as np
import pytest
from danube import shapes


def closed(f):
    return not shapes.borders(f)


def test_ring_volume():
    ring = [(10 * math.cos(a), 10 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
    loop = [(100 * math.cos(a), 100 * math.sin(a), 0) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    v, f, _ = shapes.sweep(loop, ring, .01, math.inf, lambda n: None, ring=True)
    assert closed(f) and abs(shapes.volume(v, f) / (2 * math.pi ** 2 * 100 * 100) - 1) < .005


def test_square_corner_keeps_its_width():
    box = [(-5, -5), (5, -5), (5, 5), (-5, 5)]
    v, f, _ = shapes.sweep([(0, 0, 0), (100, 0, 0), (100, 100, 0)], box, 1, math.inf, lambda n: None, smooth=False)
    assert closed(f) and np.allclose((v.min(0), v.max(0)), ((0, -5, -5), (105, 100, 5)))


def test_smooth_matches_known_cube_limit():
    v = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    assert shapes.volume(v, f) > 0
    w, g = shapes.smooth(v, f, 1, None)
    assert len(w) == 26 and len(g) == 24 and closed(g)
    assert np.allclose(w[0], np.full(3, 2 / 9))
    w, g = shapes.smooth(v, f, 2, 30)
    assert abs(shapes.volume(w, g) - 1) < 1e-9


NOTCHED = [(9, 0), (9, 1), (1, 1), (1, 9), (0, 9), (0, 0)]


def end_area(v, f, height):
    total = 0.
    for q in f:
        p = v[list(q)]
        if np.allclose(p[:, 2], height):
            total += sum(np.linalg.norm(np.cross(p[k] - p[0], p[k + 1] - p[0])) for k in range(1, len(q) - 1)) / 2
    return total


@pytest.mark.parametrize('size', [1e-6, 1, 1e6])
@pytest.mark.parametrize('start', range(6))
@pytest.mark.parametrize('way', [1, -1])
def test_a_notched_end_is_filled_only_inside_its_outline(size, start, way):
    outline = [(x * size, y * size) for x, y in (NOTCHED[start:] + NOTCHED[:start])[::way]]
    v, f, _ = shapes.sweep([(0, 0, 0), (0, 0, 9 * size)], outline, size, math.inf, lambda n: None, smooth=False)
    assert closed(f)
    assert shapes.volume(v, f) == pytest.approx(153 * size ** 3)
    assert end_area(v, f, 0) == pytest.approx(17 * size ** 2)
    assert end_area(v, f, 9 * size) == pytest.approx(17 * size ** 2)


def test_a_round_end_stays_one_face():
    outline = [(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 40, endpoint=False)]
    f = shapes.sweep([(0, 0, 0), (0, 0, 1)], outline, 1, math.inf, lambda n: None, smooth=False)[1]
    assert sorted(len(q) for q in f)[-2:] == [40, 40]


@pytest.mark.parametrize('outline', [
    [(0, 0), (4, 4), (4, 0), (0, 4)],
    [(math.cos(a), math.sin(a)) for a in np.arange(5) * 4 * math.pi / 5],
])
def test_an_outline_that_crosses_itself_has_no_end_to_fill(outline):
    with pytest.raises(shapes.Impossible, match='outline crosses itself'):
        shapes.sweep([(0, 0, 0), (0, 0, 1)], outline, 1, math.inf, lambda n: None, smooth=False)
