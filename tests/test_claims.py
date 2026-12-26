import numpy as np
import pytest
from danube import DanubeError, build, fingerprint, measure
from danube.__main__ import main

BOXES = '''
def block(x, size=10):
    return sweep([(x, 0, 0), (x, 0, size)], outline=[(-size/2, -size/2), (size/2, -size/2), (size/2, size/2), (-size/2, size/2)], smooth=False)
a = block(0)
b = block(30)
'''


def ask(line, before=BOXES):
    return build(before + line).claims()[-1]


@pytest.mark.parametrize('line, verdict, size', [
    ('claim(a, "apart", b, by=19)', 'true', 20),
    ('claim(a, "apart", b, by=21)', 'false', 20),
    ('claim(a, "apart", b, by=20)', "can't tell", 20),
    ('claim(a, "touches", b, within=1)', 'false', 20),
    ('claim(a, "touches", b, within=21)', 'true', 20),
    ('claim(a, "spans", axis="z", low=9, high=11)', 'true', 10),
    ('claim(a, "spans", axis="z", low=11)', 'false', 10),
])
def test_answers_match_known_distances(line, verdict, size):
    got = ask(line)
    assert got.verdict == verdict and got.measured == pytest.approx(size)


def test_curved_things_answer_within_their_error():
    balls = 'def ball(x):\n    return lathe([(50*sin(pi*i/40), -50*cos(pi*i/40)) for i in range(41)], error=0.5)\na = ball(0)\nb = ball(0)\nb.move((110, 0, 0))\n'
    assert ask('claim(a, "apart", b, by=5)', balls).verdict == 'true'
    assert ask('claim(a, "apart", b, by=10)', balls).verdict == "can't tell"
    assert ask('claim(a, "apart", b, by=15)', balls).verdict == 'false'


def test_inside_knows_in_out_and_crossing():
    start = BOXES + 'big = block(0, 40)\na.move((0, 0, 15))\n'
    assert ask('claim(a, "inside", big)', start).verdict == 'true'
    assert ask('claim(big, "inside", a)', start).verdict == 'false'
    assert ask('claim(b, "inside", a)', start).verdict == 'false'
    assert ask('big.move((25, 0, 0))\nclaim(a, "inside", big)', start).verdict != 'true'


def test_inside_does_not_guess_about_an_open_shape():
    text = BOXES + 'sheet = surface([[(-90, -90, 50), (90, -90, 50)], [(-90, 90, 50), (90, 90, 50)]])\n'
    assert ask('claim(a, "inside", sheet)', text).verdict == "can't tell"


def test_a_claim_is_about_the_finished_scene():
    assert ask('claim(a, "touches", b, within=1)\nb.move((-20, 0, 0))').verdict == 'true'
    assert ask('claim(a, "touches", b, within=1)\nb.remove()').verdict == "can't tell"


def test_a_held_thing_is_measured_against_its_holder():
    text = BOXES + 'a.mark("roof", (0, 0, 10))\nb.attach(a.roof, gap=3)\n'
    got = ask('claim(b, "touches", a, within=4)', text)
    assert got.verdict == 'true' and got.measured == pytest.approx(3)
    assert ask('alone = group([a])\nclaim(alone, "touches", a, within=4)').verdict == "can't tell"


def test_a_claim_never_changes_the_mesh():
    plain = fingerprint(build(BOXES).meshes())
    made = build(BOXES + 'claim(a, "touches", b, within=1)\nclaim(a, "inside", b)')
    made.claims()
    assert fingerprint(made.meshes()) == plain


@pytest.mark.parametrize('line', ['claim(a, "likes", b)', 'claim(a, "touches", b)', 'claim(a, "touches", within=1)', 'claim(a, "apart", b, by=-1)',
                                  'claim(a, "spans", axis="z")', 'claim(a, "spans", axis="q", low=1)', 'claim(a, "touches", a, within=1)', 'claim(3, "inside", a)'])
def test_bad_claims_are_refused(line):
    with pytest.raises(DanubeError, match='claim'):
        build(BOXES + line)


def test_too_much_work_is_not_a_guess(monkeypatch):
    monkeypatch.setattr(measure, 'PAIRS', 1)
    assert ask('claim(a, "apart", b, by=1)').verdict == "can't tell"


def dense(t, n=24):
    i, j = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)]).T / n
    return t[0] + i[:, None] * (t[1] - t[0]) + j[:, None] * (t[2] - t[0])


def test_distance_agrees_with_dense_sampling():
    rng = np.random.default_rng(8)
    for _ in range(400):
        s, t = rng.normal(size=(3, 3)), rng.normal(size=(3, 3)) + rng.normal(size=3) * rng.choice([0, 1, 3])
        rough = np.linalg.norm(dense(s)[:, None] - dense(t)[None], axis=2).min()
        cell = max(np.linalg.norm(x - np.roll(x, 1, 0), axis=1).max() for x in (s, t)) / 24
        exact = measure.distance(s[None], t[None])
        assert exact <= rough + 1e-9 and rough - exact <= 2 * cell


def test_pruned_distance_equals_every_pair():
    rng = np.random.default_rng(9)
    for _ in range(40):
        s = rng.normal(size=(30, 1, 3)) * 4 + rng.normal(size=(30, 3, 3))
        t = rng.normal(size=(40, 1, 3)) * 4 + rng.normal(size=(40, 3, 3)) + rng.normal(size=3) * 12
        i, j = np.indices((30, 40)).reshape(2, -1)
        assert measure.distance(s, t) == pytest.approx(measure.triangle_to_triangle(s[i], t[j]).min(), abs=1e-12)


def test_the_command_reports_the_verdict(tmp_path, capsys):
    path = tmp_path / 'boxes.danube'
    for line, code in (('claim(a, "apart", b, by=5)', 0), ('claim(a, "apart", b, by=50)', 1), ('claim(a, "apart", b, by=20)', 3), ('claim(', 2)):
        path.write_text(BOXES + line)
        assert main(['check', str(path)]) == code
    out = tmp_path / 'boxes.obj'
    path.write_text(BOXES)
    assert main(['build', str(path), '-o', str(out)]) == 0
    assert out.read_text().count('\no ') == 1 and 'f 1 ' in out.read_text()
    capsys.readouterr()


TINY_BALL = "def ball(x):\n    b = lathe([(sin(pi*i/40), -cos(pi*i/40)) for i in range(41)], error=0.05)\n    b.scale(100)\n    b.move((x, 0, 0))\n    return b\n"


def test_scaling_a_thing_scales_its_error():
    got = ask('a = ball(0)\nb = ball(202)\nclaim(a, "apart", b, by=1)', TINY_BALL)
    assert got.verdict == "can't tell" and got.error > 1


def test_scattered_sizes_scale_the_error():
    text = 'host = sweep([(0, 0, 0), (0, 0, 100)], radius=5)\ns = scatter(lambda i: lathe([(0, 0), (1, 0), (1, 2), (0, 2)], error=.05), along=host, count=3, size=20, sink=0, turn=0, angle=0)\n'
    small = build(text.replace('size=20', 'size=1')).things[0].held[0].leaves()[0].error
    assert build(text).things[0].held[0].leaves()[0].error == pytest.approx(20 * small)


def test_a_coarse_part_does_not_widen_other_claims():
    got = ask('rough = lathe([(0, 0), (50, 0), (0, 50)], error=5)\nrough.move((500, 0, 0))\nclaim(a, "apart", b, by=19.999)')
    assert got.verdict == 'true' and got.error < 1e-6


@pytest.mark.parametrize('line, change', [
    ('claim(a, "apart", b, by=25)', 5),
    ('claim(a, "touches", b, within=2)', -18),
    ('claim(a, "spans", axis="z", low=12)', 2),
    ('claim(a, "spans", axis="z", high=7)', -3),
    ('claim(a, "apart", b, by=5)', 0),
])
def test_an_answer_says_how_much_must_change(line, change):
    assert ask(line).change == pytest.approx(change)


def test_an_answer_says_where_it_measured():
    p, q = np.array(ask('claim(a, "apart", b, by=1)').between)
    assert p[0] == pytest.approx(5) and q[0] == pytest.approx(25) and np.linalg.norm(p - q) == pytest.approx(20)
    low, high = ask('claim(a, "spans", axis="z", low=1)').between
    assert (low[2], high[2]) == (0, 10)


def test_an_undecided_answer_names_the_part_to_refine():
    got = ask('fine = lathe([(0, 0), (50, 0), (0, 50)], error=.01)\nrough = lathe([(0, 0), (50, 0), (0, 50)], error=2)\nrough.move((110, 0, 0))\nclaim(fine, "apart", rough, by=10)', '')
    assert got.verdict == "can't tell" and 'rough' in got.why and 'line 2' in got.why


@pytest.mark.parametrize('unit', [1e-5, 1, 1e5])
def test_answers_do_not_depend_on_the_unit(unit):
    text = f'def block(x):\n    s = {unit}\n    return sweep([(x*s, 0, 0), (x*s, 0, 10*s)], outline=[(-5*s, -5*s), (5*s, -5*s), (5*s, 5*s), (-5*s, 5*s)], smooth=False)\na = block(0)\nb = block(30)\n'
    assert ask(f'claim(a, "apart", b, by={19.99 * unit})', text).verdict == 'true'
    assert ask(f'claim(a, "apart", b, by={20.01 * unit})', text).verdict == 'false'


def test_the_two_nearest_points_are_as_far_apart_as_the_distance():
    chance = np.random.default_rng(4)
    for _ in range(300):
        s, t = chance.normal(size=(2, 1, 3, 3))
        t = t + chance.choice([0, .5, 3])
        size, (p, q) = measure.closest(s, t)
        assert np.linalg.norm(p - q) == pytest.approx(size, abs=1e-7)
