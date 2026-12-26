import numpy as np
import pytest
from danube import build, fingerprint, measure
from danube.claims import triangles

BALL = 't = lathe([(10*sin(pi*i/20), -10*cos(pi*i/20)) for i in range(21)], error=ERROR)\n'
BEND = 't = sweep([(0, 0, 0), (30, 0, 20), (40, 30, 40), (0, 40, 60)], error=ERROR, '
SQUARE = 'outline=[(-6, -6), (6, -6), (6, 6), (-6, 6)]'
SHEET = 't = surface(lambda u, v: (u, v, 0), u=(0, 40), v=(0, 10), error=ERROR, step=STEP)\n'
SHAPES = {
    'lathe': BALL,
    'round sweep': BEND + 'radius=6)',
    'scaled sweep': BEND + 'radius=6, scale=lambda s: 1 + sin(3*pi*s)*.6)',
    'twisted sweep': BEND + SQUARE + ', twist=180)',
    'ring': 't = sweep([(50*cos(2*pi*i/8), 50*sin(2*pi*i/8), 0) for i in range(8)], radius=8, ring=True, error=ERROR)',
    'slotted tube': BEND + 'radius=6, closed=False)',
    'circle outline': 't = sweep([(0, 0, 0), (0, 0, 60)], outline=circle(10, error=ERROR), scale=lambda s: 3 - s, error=ERROR, smooth=False)',
    'curve path': 't = sweep(curve([(0, 0, 0), (30, 0, 20), (40, 30, 40)], error=ERROR), radius=3, smooth=False, error=ERROR)',
    'surface': 't = surface(lambda u, v: (u, v, u*v/10), u=(-10, 10), v=(-10, 10), error=ERROR)',
    'thick surface': 't = surface(lambda u, v: (u, v, u*v/10), u=(-10, 10), v=(-10, 10), error=ERROR, thickness=3)',
    'scale': BALL + 't.scale((1, 1, 6))',
    'push': BALL + 't.push((10, 0, 0), size=8, amount=-4, edge=1)',
    'push along a line': BALL + 't.push([(10, 0, -5), (10, 0, 5)], size=6, amount=-3, edge=.8)',
    'swell': BALL + 't.swell(lambda x, y, z: sin(z/2))',
    'swell of an open sheet': 't = sweep([(0, 0, 0), (60, 0, 20), (100, 60, 40), (60, 140, 60)], outline=[(6*cos(i*pi/12), 6*sin(i*pi/12)) for i in range(12)], closed=False, error=ERROR)\nt.swell(4)',
    'thicken a long sheet': 't = sweep([(0, 0, 0), (60, 0, 20), (100, 60, 40), (60, 140, 60)], outline=[(6*cos(i*pi/12), 6*sin(i*pi/12)) for i in range(12)], closed=False, error=ERROR)\nt.thicken(2)',
    'warp': SHEET + 't.warp(lambda x, y, z: (x, y, z + 3*sin(x/4)))',
    'thicken': BEND + 'outline=[(6*cos(i*pi/12), 6*sin(i*pi/12)) for i in range(12)], closed=False)\nt.thicken(2)',
    'cut': BALL + 't.cut(lambda x, y, z: x - 4 + z*z/20)',
}


def made(text, error, step):
    leaves = build(text.replace('ERROR', str(error)).replace('STEP', str(step))).leaves()
    return np.concatenate([triangles(q) for q in leaves]), max(q.error for q in leaves)


def farthest(mine, theirs):
    chance = np.random.default_rng(1)
    size = np.linalg.norm(np.cross(mine[:, 1] - mine[:, 0], mine[:, 2] - mine[:, 0]), axis=1)
    which, share = chance.choice(len(mine), 120, p=size / size.sum()), chance.dirichlet([1, 1, 1], 120)
    share[:40] = 1 / 3
    points = (mine[which] * share[:, :, None]).sum(1)
    return max(measure.distance(np.repeat(p[None, None], 3, 1), theirs) for p in points)


@pytest.mark.parametrize('name', SHAPES)
def test_no_mesh_is_further_from_its_shape_than_it_says(name):
    rough, said = made(SHAPES[name], .5, 3)
    fine, rest = made(SHAPES[name], .05, .5)
    assert max(farthest(rough, fine), farthest(fine, rough)) <= said + rest


def test_flat_and_stated_shapes_are_exact():
    for text in ('t = sweep([(0, 0, 0), (0, 0, 20)], smooth=False, ' + SQUARE + ')',
                 't = lathe([(0, 0), (5, 0), (5, 9), (0, 9)], sides=8)',
                 't = sweep([(0, 0, 0), (0, 0, 60), (60, 0, 60)], smooth=False, ' + SQUARE + ')'):
        assert build(text).leaves()[0].error < 1e-9


def test_bending_a_coarse_mesh_counts_what_it_misses():
    block = 't = sweep([(0, 0, 0), (0, 0, 40)], smooth=False, ' + SQUARE + ')\n'
    assert build(block + 't.warp(lambda x, y, z: (x + z*z/40, y, z))').leaves()[0].error > 9


def test_measuring_a_formula_never_changes_the_program():
    text = BALL.replace('ERROR', '.5') + 'seen = []\ndef rule(x, y, z):\n    seen.append(1)\n    return (x*2, y, z)\nt.warp(rule)\nfor k in seen:\n    sweep([(0, 0, 0), (0, 0, 9)], radius=k)\nclaim(t, "spans", axis="x", low=1)'
    made = build(text)
    assert len(made.leaves()) == 2 and np.isinf(made.leaves()[0].error)
    got = made.claims()[0]
    assert got.verdict == "can't tell" and 'cannot be measured' in got.why


def test_measuring_costs_the_program_no_steps():
    plain, warped = (build(BALL.replace('ERROR', '.5') + 't.warp(lambda x, y, z: (x*2, y, z))\n' * k) for k in (1, 2))
    bare = build(BALL.replace('ERROR', '.5'))
    assert warped.steps - plain.steps == plain.steps - bare.steps
    assert fingerprint(plain.meshes()) != fingerprint(warped.meshes())
