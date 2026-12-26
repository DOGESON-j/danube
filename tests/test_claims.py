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
