import math
import numpy as np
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
