import json
import platform
from pathlib import Path
import numpy as np
import pytest
from danube import build, fingerprint

EXAMPLES = Path(__file__).parent.parent / 'examples'
GOLDEN = json.loads((Path(__file__).parent / 'golden.json').read_text())
HERE = {'system': platform.system(), 'machine': platform.machine(), 'numpy': np.__version__}


def facts(meshes):
    points = np.concatenate([m[0] for m in meshes.values()])
    return {'points': len(points), 'faces': sum(len(m[1]) for m in meshes.values()), 'low': points.min(0).tolist(), 'high': points.max(0).tolist()}


def one():
    v = np.arange(24, dtype=float).reshape(8, 3)
    return {'a': [v, [(0, 1, 2), (3, 4, 5, 6)], {'heat': np.arange(8.0)}], 'b': [v + 1, [(0, 1, 2)]]}


def bit(m):
    m['a'][0][3, 1] = np.nextafter(m['a'][0][3, 1], np.inf)


def swap_faces(m):
    m['a'][1].reverse()


def turn_face(m):
    m['a'][1][0] = (1, 2, 0)


def rename(m):
    m['c'] = m.pop('b')


def reorder(m):
    m['a'] = m.pop('a')


def field(m):
    m['a'][2]['heat'][0] = 1


def kind(m):
    m['a'][0] = m['a'][0].astype('f4')


def negative_zero(m):
    m['a'][0][0, 0] = -0.0


@pytest.mark.parametrize('harm', [bit, swap_faces, turn_face, rename, reorder, field, kind, negative_zero])
def test_every_planted_fault_is_caught(harm):
    m = one()
    harm(m)
    assert fingerprint(one()) == fingerprint(one()) != fingerprint(m)


@pytest.mark.parametrize('name', sorted(GOLDEN['programs']))
def test_examples_still_mean_the_same(name):
    want = GOLDEN['programs'][name]
    meshes = build((EXAMPLES / name).read_text(), EXAMPLES).meshes()
    got = facts(meshes)
    assert (got['points'], got['faces']) == (want['points'], want['faces'])
    assert np.allclose(got['low'] + got['high'], want['low'] + want['high'], atol=1e-3)
    if HERE == GOLDEN['made_on']:
        assert fingerprint(meshes) == want['fingerprint']
