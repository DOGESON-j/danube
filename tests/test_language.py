import glob
import os
import random
import re
import tempfile
from pathlib import Path
import numpy as np
import pytest
from danube import DanubeError, build, shapes

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = os.path.join(HERE, '..', 'examples')


def refuse(text, *words, **limits):
    try:
        r = build(text, HERE, limits or None)
    except DanubeError as e:
        assert all(w in str(e) for w in words), f'{text!r}: {e}'
        return str(e)
    raise AssertionError(f'was accepted: {text!r}')


def test_same_text_same_mesh():
    text = open(os.path.join(EXAMPLES, 'first.danube')).read()
    a, b = build(text, HERE).meshes(), build(text, HERE).meshes()
    assert list(a) == list(b) and all(np.array_equal(a[k][0], b[k][0]) and a[k][1] == b[k][1] for k in a)


def test_any_mesh_is_kept_exactly():
    rng = np.random.default_rng(4)
    v = rng.normal(size=(200, 3)) * np.array([1e-7, 1, 1e6])
    f = [tuple(rng.choice(200, k, replace=False).tolist()) for k in rng.integers(3, 9, 300)]
    text = f'thing = mesh({[tuple(p) for p in v.tolist()]!r}, {f!r})'
    got = build(text).meshes()['thing']
    assert np.array_equal(got[0], v) and [tuple(q) for q in got[1]] == f
    moved = build(text + '\nthing.move((1, 2, 3))\nthing.move((-1, -2, -3))').meshes()['thing']
    assert np.allclose(moved[0], v, atol=1e-6)


def test_attach_and_take_off():
    text = 'a = lathe([(0, 0), (30, 0), (30, 50), (0, 50)])\nb = lathe([(0, 0), (10, 0), (10, 80), (0, 80)])\n'
    on = build(text + 'b.attach(a.top)')
    assert np.allclose(on.names['b'].box()[0][2], 50) and on.inspect()['ok']
    tipped = build(text + 'b.attach(a.top)\na.move(turn=90, axis="x", about=(0, 0, 0))')
    assert np.allclose(tipped.names['b'].box()[0][1], -130)
    off = build(text + 'b.attach(a.top)\nb.detach()\na.move((500, 0, 0))')
    assert np.allclose(off.names['b'].box()[0], (-10, -10, 50), atol=1e-6)
    report = off.inspect()
    assert not report['ok'] and 'floats' in report['problems'][0][2]
    assert build(text + 'b.move((100, 0, 0))').inspect()['ok']


def test_attached_gap_is_found():
    text = 'a = lathe([(0, 0), (30, 0), (30, 50), (0, 50)])\nb = lathe([(0, 0), (10, 0), (10, 80), (0, 80)])\na.mark("wrong", (90, 0, 20))\nb.attach(a.wrong)'
    assert any('does not touch' in p[2] for p in build(text).inspect()['problems'])


def test_hidden_flipped_and_torn_are_found():
    cube = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]

    def box(low, high, faces):
        return f'mesh({[(x, y, z) for x in (low, high) for y in (low, high) for z in (low, high)]!r}, {faces!r})'
    good = build('a = ' + box(0, 100, cube)).inspect()
    assert good['ok'] and good['quads'] == 1
    assert any('inside out' in p[2] for p in build('a = ' + box(0, 100, [q[::-1] for q in cube])).inspect()['problems'])
    assert any('opposite' in p[2] for p in build('a = ' + box(0, 100, [cube[0][::-1]] + cube[1:])).inspect()['problems'])
    assert any('border' in p[2] for p in build('a = ' + box(0, 100, cube[1:])).inspect()['notes'])
    assert any('hidden' in p[2] for p in build('a = ' + box(0, 100, cube) + '\nb = ' + box(40, 60, cube)).inspect()['problems'])


def test_curves_join_point_to_point():
    rows = [[(x, 0, 0), (x, 20 + 60 * k, 0), (x, 22 + 60 * k, 30), (x, 100, 30)] for x, k in zip(range(0, 250, 50), (0, 0, .5, 1, 1))]
    rule, us, vs = shapes.through([np.array(r, float) for r in rows])
    for j in range(4):
        got = rule(us, vs[j:j + 1])[:, 0]
        assert np.abs(got - np.array([r[j] for r in rows])).max() < 1e-9
    fine = rule(np.linspace(us[0], us[-1], 400), vs[2:3])[:, 0, 2]
    assert np.abs(fine - 30).max() < 1e-9


def test_a_vertical_sweep_keeps_its_outline_in_place():
    p = build('a = sweep([(0, 0, 0), (0, 0, 5)], outline=[(0, 0), (3, 0), (3, 7), (0, 7)], smooth=False)', HERE).meshes()['a'][0]
    assert np.allclose([p.min(0), p.max(0)], [(0, 0, 0), (3, 7, 5)])


def test_a_closed_lathe_outline_is_hollow():
    text = 'a = lathe([(90, 0), (100, 0), (100, 10), (90, 10), (90, 0)], error=0.01)'
    v, f = build(text, HERE).meshes()['a'][:2]
    assert abs(shapes.volume(np.asarray(v), f) / (np.pi * 1900 * 10) - 1) < 1e-3
    assert np.hypot(*np.asarray(v)[:, :2].T).min() > 89.9


def test_lathe_forgives_rounding():
    r = build('''
r = 41
a = lathe(curve([(r - 4, -1), (r - 3.2, 5), (r - 1, 8), (r + 1.2, 6.5), (r + 1.8, -1)], error=0.02) + [(r - 4, -1 + 1e-12)])
b = lathe([(0, 1)] + curve([(6, 1), (6, 6), (4.8, 7.6), (0, 8)], error=0.02))
b.move((0, 0, -2))
c = lathe([(0, 0), (11, 0), (11, 0), (12, 2), (0, 2)])
''', HERE).inspect()
    assert r['ok'] and not any('no area' in n[2] for n in r['notes']), r


def test_a_wall_made_twice_is_found():
    box = [(0, 0, 0), (9, 0, 0), (9, 9, 0), (0, 9, 0)]
    tent = f'a = mesh({box + box}, [(0, 1, 2, 3), (7, 6, 5, 4)])'
    assert any('on top of others' in p[2] for p in build(tent, HERE).inspect()['problems'])


def test_steps_that_do_nothing_are_refused():
    rod = 'a = sweep([(0, 0, 0), (0, 0, 100)], radius=10, step=5)\n'
    refuse(rod + 'a.push((0, 500, 0), 20, 5, edge=1)', 'line 2', 'changed nothing', 'mm away')
    refuse(rod + 'a.swell(0)', 'changed nothing')
    build(rod + 'a.push((10, 0, 50), 20, 5, edge=1)')


def test_shape_values_are_never_filled_in():
    stem = 's = sweep([(0, 0, 0), (0, 0, 100)], radius=10, step=5)\nbit = lathe([(0, 0), (2, 0), (2, 5), (0, 5)])\n'
    refuse(stem + 's.push((10, 0, 50), 20, 5)', 'line 3', 'push needs edge=;')
    refuse(stem + 'scatter(bit, along=s, count=3)', 'line 3', 'scatter needs sink=, turn=, angle=;')
    refuse(stem + 'scatter(bit, along=s, count=3, turn=90, angle=60, sink=1, wobble=5)', 'scatter needs seed=;')
    refuse(stem + 'scatter(bit, along=s, count=3, turn=90, angle=60, sink=1, size=(1, 2))', 'scatter needs seed=;')
    refuse(stem + 'scatter(bit, over=s, count=3)', 'scatter needs sink=, seed=;')
    refuse(stem + 'scatter(bit, over=s, count=3, sink=0, seed=1, toward=(1, 0, 0))', 'scatter needs within=;')


def test_only_the_values_that_matter_are_asked_for():
    stem = 's = sweep([(0, 0, 0), (0, 0, 100)], radius=10, step=5)\nbit = lathe([(0, 0), (2, 0), (2, 5), (0, 5)])\n'
    build(stem + 'scatter(bit, along=s, count=3, turn=0, angle=0, sink=0)')
    build(stem + 'scatter(bit, over=s, count=3, sink=0, seed=0)')
    build(stem + 'scatter(bit, over=s, count=3, sink=0, seed=1, toward=(1, 0, 0), within=45)')


def test_push_follows_the_surface():
    rod = 'a = sweep([(0, 0, 0), (0, 0, 100)], radius=10, step=1)\n'
    for x, y in ((10, 0), (-10, 0), (0, 10), (0, -10)):
        v = build(rod + f'a.push(({x}, {y}, 50), 8, 5, edge=1)').meshes()['a'][0]
        assert abs((v @ np.array([x, y, 0]) / 10).max() - 15) < .3


def test_formulas_stay_within_their_error():
    ball = 'a = surface(lambda u, v: (100*cos(u)*sin(v), 100*sin(u)*sin(v), 100*cos(v)), u=(0, 2*pi), v=(0, pi), error={})'
    for error in (1, .1, .01):
        r = build(ball.format(error))
        v, f = r.meshes()['a'][:2]
        t = v[shapes.fans(f)]
        spots = np.concatenate([np.einsum('k,nkj->nj', np.array(w), t) for w in ((1/3, 1/3, 1/3), (.5, .5, 0), (0, .5, .5), (.5, 0, .5))])
        assert np.abs(np.linalg.norm(v, axis=1) - 100).max() < 1e-9
        assert (100 - np.linalg.norm(spots, axis=1)).max() <= error * 1.01, error
        assert r.inspect()['ok'] and not shapes.borders(f)
    bowl = 'a = surface(lambda x, y: (x, y, (x*x + y*y)/50), u=(-100, 100), v=(-100, 100), error=0.1)'
    v, f = build(bowl).meshes()['a'][:2]
    c = v[shapes.fans(f)].mean(1)
    assert np.abs(c[:, 2] - (c[:, 0] ** 2 + c[:, 1] ** 2) / 50).max() <= .1
    refuse('a = surface(lambda x, y: (x, y, 1/x), u=(-1, 1), v=(0, 1))')
    v = build('a = surface(lambda x, y: (x, y, where(x > 0.3, 50, 0)), u=(-1, 1), v=(0, 1))').meshes()['a'][0]
    assert max(v[v[:, 2] < 25][:, 0].max(), .3) - min(v[v[:, 2] > 25][:, 0].min(), .3) < .1


def test_solids_keep_sharp_edges():
    r = build('a = solid(lambda x, y, z: max(max(abs(x), abs(y), abs(z)) - 50, 30 - sqrt(x*x + y*y)), (-60, -61, -62), (60, 61, 62), 3)')
    v, f = r.meshes()['a'][:2]
    assert abs(shapes.volume(v, f) / (1e6 - np.pi * 900 * 100) - 1) < .002
    assert np.abs(np.abs(v).max(0) - 50).max() < .01 and r.inspect()['ok']


def test_cut_is_exact_and_fills_flat_cuts():
    pipe = 'a = lathe([(20, 0), (30, 0), (30, 100), (20, 100), (20, 0)], sides=64)\n'
    whole = shapes.volume(*build('a = lathe([(0, 0), (30, 0), (30, 100), (0, 100)], sides=64)').meshes()['a'][:2])
    for n, rule in enumerate(('z - 40', 'x + 0.3*z - 20', 'y')):
        r = build('a = lathe([(0, 0), (30, 0), (30, 100), (0, 100)], sides=64)\nb = a.copy()\na.cut(lambda x, y, z: ' + rule + ', fill=True)\nb.cut(lambda x, y, z: -(' + rule + '), fill=True)')
        parts = [shapes.volume(*m[:2]) for m in r.meshes().values()]
        assert abs(sum(parts) / whole - 1) < 1e-9 and min(parts) > 0, rule
        assert not any(shapes.borders([tuple(q) for q in m[1]]) for m in r.meshes().values()), rule
        assert not any('opposite' in p[2] or 'inside out' in p[2] for p in r.inspect()['problems']), rule
    ring = '[(60*cos(t*pi/24), 60*sin(t*pi/24), 0) for t in range(48)]'
    r = build('a = sweep(' + ring + ', radius=15, ring=True)\na.cut(lambda x, y, z: z, fill=True)')
    v, f = r.meshes()['a'][:2]
    assert not shapes.borders([tuple(q) for q in f]) and abs(shapes.volume(v, f) / (np.pi ** 2 * 60 * 225) - 1) < .02
    refuse(pipe + 'a.cut(lambda x, y, z: z - 500)', 'changed nothing')
    refuse(pipe + 'a.cut(lambda x, y, z: z + 500)', 'remove all')
    kept = build('a = mesh([(0,0,0),(10,0,0),(10,10,0),(0,10,0)], [(0,1,2,3)], uv=[(0.0,0.0),(1.0,0.0),(1.0,1.0),(0.0,1.0)])\na.cut(lambda x, y, z: x - 4)').meshes()['a']
    assert np.allclose(kept[2]['uv'] * 10, kept[0][:, :2])


def test_second_look_reports_measurements():
    text = 'a = solid(lambda x, y, z: max(abs(x), abs(y), abs(z)) - 50, (-60, -61, -62), (60, 61, 62), 5)\nb = a.copy()\nb.move((200, 0, 0))'
    lines = build(text).look()
    assert any('1200 mm of edges' in k for k in lines) and any('10000 mm2' in k for k in lines) and any('exact copies' in k for k in lines), lines


def test_a_solid_sharpens_itself_where_the_form_is_fine():
    from danube.checks import borders_count
    form = 'sqrt(x*x + y*y + z*z) - 30 + 1.5*exp(-(z/1)**4)'
    r = build(f'a = solid(lambda x, y, z: {form}, (-33, -34, -35), (34, 35, 36), 3, error=0.05)', HERE)
    v, f = r.meshes()['a'][:2]
    t = v[shapes.fans([tuple(q) for q in f])].mean(1)
    off = np.abs(np.linalg.norm(t, axis=1) - 30 + 1.5 * np.exp(-t[:, 2] ** 4))
    assert np.quantile(off, .99) < 0.06, np.quantile(off, [.5, .9, .99, 1])
    assert borders_count(f) == (0, 0) and not r.inspect()['problems']


def test_a_solid_stays_inside_the_error_it_was_asked_for():
    for error in (1, .1, .01):
        v, f = build(f'a = solid(lambda x, y, z: hypot(hypot(x, y), z) - 100, (-111, -112, -113), (112, 113, 114), 10, error={error})', HERE).meshes()['a'][:2]
        t = v[shapes.fans([tuple(q) for q in f])]
        spots = np.concatenate([np.einsum('k,nkj->nj', np.array(w), t) for w in ((1/3, 1/3, 1/3), (.5, .5, 0), (0, .5, .5), (.5, 0, .5))])
        assert np.abs(np.linalg.norm(spots, axis=1) - 100).max() <= error


def test_maths_words():
    r = build('a = solve(lambda x: x*x - 2, 0, 2)\nb = area(lambda x: x*x, 0, 3)\nc = slope(lambda x: sin(x), 0)\nd = cross((1, 0, 0), (0, 1, 0))\ne = length((3, 4, 0))\nthing = lathe([(0, 0), (5, 0), (5, 5)])').names
    assert abs(r['a'] ** 2 - 2) < 1e-12 and abs(r['b'] - 9) < 1e-9 and abs(r['c'] - 1) < 1e-6 and r['d'] == (0, 0, 1) and r['e'] == 5


def test_detail_dial_makes_a_finer_mesh_of_the_same_form():
    text = open(os.path.join(EXAMPLES, 'first.danube')).read()
    a, b = build(text, HERE).inspect(), build(text, HERE, detail=8).inspect()
    assert b['points'] > 3 * a['points'] and np.allclose(a['size'], b['size'], atol=1.5)


def test_nearly_touching_solids_stay_clean():
    from danube.checks import borders_count
    for gap in (0.02, 0.3, 0.9):
        r = build(f"""
def two(x, y, z):
    a = sqrt((x + 7)**2 + (y + 5)**2 + (z - 3)**2) - 10
    b = sqrt((x - 7 - {gap})**2 + (y - 7)**2 + (z + 4)**2) - 10
    return where(sin(x*2.1)*sin(y*1.9)*sin(z*2.3) > 0.55, 1, 0)*3 + min(a, b)
s = solid(two, low=(-20, -20, -20), high=(20, 22, 20), cell=0.9)
""")
        v, f = list(r.meshes().values())[0][:2]
        assert borders_count(f) == (0, 0), borders_count(f)


def test_star_and_generator():
    r = build("""
parts = [circle(4) for i in range(3)]
g = group(*[lathe([(0, 0), (5, 0), (5, 4), (0, 4)]).move((i*20, 0, 0)) for i in range(4)])
h = lathe([(0, 0), (sum(k for k in range(5)), 0), (3, 9 + max(*[1, 2, 5])), (0, 14)])
""")
    assert len(r.meshes()) == 5


def test_a_file_can_share_plain_numbers():
    folder = Path(tempfile.mkdtemp())
    (folder / 'sizes.danube').write_text('WIDE = 700\nSPOT = (1, 2, 3)\n')
    (folder / 'both.danube').write_text('HIGH = 90\npost = sweep([(0, 0, 0), (0, 0, HIGH)], radius=5)\n')
    text = 's = use("sizes.danube")\nb = use("both.danube")\nbar = sweep([(0, 0, 0), (s.WIDE, 0, 0)], radius=s.SPOT[2])\nmast = sweep([(0, 0, 0), (0, 0, b.HIGH)], radius=2)'
    made = build(text, folder).meshes()
    assert abs(made['bar'][0][:, 0].max() - 700) < 1e-6 and abs(made['mast'][0][:, 2].max() - 90) < 1e-6
    try:
        build('s = use("sizes.danube")\nx = s.TALL', folder)
    except DanubeError as e:
        assert 'TALL' in str(e)
    else:
        raise AssertionError('a missing name was accepted')


def test_tables_are_looked_up_shared_and_never_changed():
    folder = Path(tempfile.mkdtemp())
    (folder / 'plan.danube').write_text('boxes = [{"wide": 700, "x": (10, 20)}, {"wide": 90, "x": (0, 5)}]\nbays = {4320: [("lit", 500)], 7920: []}\n')
    text = 'p = use("plan.danube")\nbar = sweep([(0, 0, 0), (p.boxes[0]["wide"], 0, 0)], radius=2)\nmast = sweep([(0, 0, 0), (0, 0, sum([p.bays[k][0][1] for k in p.bays if len(p.bays[k]) > 0]))], radius=2)'
    made = build(text, folder).meshes()
    assert abs(made['bar'][0][:, 0].max() - 700) < 1e-6 and abs(made['mast'][0][:, 2].max() - 500) < 1e-6
    refuse('t = {"a": 1}\nx = t["b"]', 'line 2', 'the table has no b', 'it has a')
    refuse('t = {"a": 1, "a": 2}', 'twice')
    refuse('t = {(1, 2): 1}', 'words or numbers')
    refuse('t = {"a": 1}\nt["a"] = 2', 'plain name')
    refuse('t = {"a": 1}\nx = t.__class__', 'not allowed')
    refuse('t = {"a": 1}\nx = t.keys()')


def test_mesh_takes_faces_as_words_or_lists():
    spots = '[(0, 0, 0), (9, 0, 0), (9, 9, 0), (0, 9, 0)]'
    a, b = (build(f'm = mesh({spots}, {faces})').meshes()['m'] for faces in ('"0,1,2,3"', '[(0, 1, 2, 3)]'))
    assert np.allclose(a[0], b[0]) and [tuple(map(int, f)) for f in a[1]] == [tuple(map(int, f)) for f in b[1]]


def test_bad_text_is_refused():
    refuse('while True:\n    pass', 'line', 'too long', steps=20000)
    refuse('def f(n):\n    return f(n)\nf(1)', 'too many times')
    refuse('a = sweep([(0, 0, 0), (0, 0, 1e9)], radius=1, step=0.001)', 'line 1')
    refuse('a = solid(lambda x, y, z: x, (0, 0, 0), (1e5, 1e5, 1e5), 1)', 'too small')
    refuse('import os', 'not part of Danube')
    refuse('a = (1).__class__', 'not allowed')
    refuse('a = range(10**12)')
    refuse('a = 9**9**9')
    refuse('a = [0] * 10**10')
    refuse('a = open("x")', 'not known')
    refuse('use("../../../../etc/passwd")')
    refuse('a = sweep([(0, 0, 0), (0, 0, 1)], radius=-1)', 'above zero')
    refuse('a = sweep([(0, 0, 0), (0, 0, 9)], radius=1)\na.fly()', 'line 2', 'fly')
    refuse('x = 1 +', 'line 1')
    refuse('(' * 5000)
    refuse('a = 1/0', 'line 1')
    refuse('a = 1e308 * 10')
    refuse('return 3')
    refuse('while True:\n    pass\nfloor = 3', 'line 3', 'already a Danube word')
    refuse('while True:\n    pass\na = missing', 'line 3', 'not known')
    refuse('a = lathe([(0, 0), (1, 0), (1, 1)])\ndef f():\n    a.push((9, 9, 9), 1, 1, edge=1)\nf()', 'line 3', 'in f', 'line 4')


def test_random_damage_never_escapes():
    rng = random.Random(7)
    texts = [open(p).read() for p in glob.glob(os.path.join(EXAMPLES, '*.danube')) if os.path.getsize(p) < 6000 and '.press(' not in open(p).read()]
    bits = ['0', '-1', '1e30', '()', '[]', 'None', '"x"', 'True', '(0, 0, 0)', 'lambda t: t', ' ', '0.001', 'a', 'pi']
    kept = refused = 0
    surprises = []
    for n in range(int(os.environ.get('ROUNDS', 400))):
        text = rng.choice(texts)
        numbers = [m.span() for m in re.finditer(r'\d+\.?\d*', text)]
        if n % 2:
            i, j = rng.choice(numbers)
            text = text[:i] + rng.choice(['0', '-1', '0.5', '1', '2', '7', '40', '1000', '1e9', str(round(float(text[i:j]) * rng.uniform(.3, 3), 2)), str(int(float(text[i:j])) + 1)]) + text[j:]
        for _ in range(0 if n % 2 else rng.randint(1, 3)):
            i = rng.randrange(len(text))
            j = min(len(text), i + rng.randint(1, 12))
            text = text[:i] + rng.choice(['', rng.choice(bits), text[rng.randrange(len(text)):][:rng.randint(1, 20)]]) + text[j:]
        try:
            r = build(text, HERE, {'points': 1_000_000, 'steps': 200_000}, .1)
            assert all(np.isfinite(v).all() for v, *_ in r.meshes().values())
            kept += 1
        except DanubeError as e:
            refused += 1
            surprises += [f'{f.kind}: {f.text[:110]}' for f in e.faults if f.line < 1 or re.search('object|NoneType|ufunc|keyword|argument|dtype|broadcast', f.text)]
    print(f'fuzz: {kept} built, {refused} refused')
    assert not surprises


def test_press_keeps_the_length_of_steel_and_leaves_a_dent():
    r = build("""
plate = surface(lambda a, b: (a, 0, b), u=(0, 400), v=(0, 300), step=10)
bolt = sweep([(200, 1, 150), (200, 9, 150)], radius=5, step=3)
plate.press([((200, 70, 150), (0, -60, 0), 40)], thick=1, free=lambda x, y, z: (1e4*min(x, 400 - x), 1e4*min(x, 400 - x), 1e4*min(x, 400 - x)), carry=bolt)
""", HERE)
    parts = r.meshes()
    v, _, fields = next(m for n, m in parts.items() if 'plate' in n)
    before = fields['before']
    grid = lambda p: p[np.lexsort((before[:, 2], before[:, 0]))].reshape(len(set(before[:, 0].round(6))), -1, 3)
    old, now = grid(before), grid(v)
    size = lambda p: np.linalg.norm(np.diff(p, axis=0), axis=2)
    assert np.abs(size(now) / size(old) - 1).max() < .045
    assert now[..., 1].min() < -8
    assert fields['bent'].max() > .5
    bolt = next(m for n, m in parts.items() if 'bolt' in n)[0]
    near = np.linalg.norm(before - (200, 0, 150), axis=1).argmin()
    assert abs(bolt[:, 1].min() - 1 - v[near, 1]) < 4


def test_press_is_still_when_the_tool_stops():
    from danube import press
    a, b = np.meshgrid(np.arange(21) * 10., np.arange(16) * 10., indexing='ij')
    v = np.stack([a.ravel(), 0 * a.ravel(), b.ravel()], 1)
    f = [(i * 16 + j, i * 16 + j + 1, i * 16 + j + 17, i * 16 + j + 16) for i in range(20) for j in range(15)]
    held = np.where((v[:, :1] < 1) | (v[:, :1] > 199), 0., 1e4) * np.ones(3)
    _, _, facts = press.press([(v, f)], [([(100, 40, 70)], (0, -35, 0), 25)], np.full(len(v), 1.), held, 0, 5000)
    assert facts['stretch'] < .01 and facts['speed'] < 500, facts


def test_hypot_measures_through_all_its_values():
    v = build('t = solid(lambda x, y, z: hypot(x, y, z) - 5, (-6, -6, -6), (6, 6, 6), 1, error=0.01)', HERE).meshes()['t'][0]
    assert np.allclose(np.linalg.norm(v, axis=1), 5, atol=.02)
    assert np.allclose(build('t = sweep([(0, 0, 0), (0, 0, hypot(2, 3, 6))], radius=1)', HERE).things[0].box()[1][2], 7)


@pytest.mark.parametrize('call', ['sin(x, y)', 'atan2(x, y, z)', 'hypot(x)', 'atan2(x)'])
def test_a_function_is_refused_the_wrong_number_of_values(call):
    with pytest.raises(DanubeError, match='needs'):
        build(f't = solid(lambda x, y, z: hypot(hypot(x, y), z) - 5 + 0*{call}, (-6, -6, -6), (6, 6, 6), 1)', HERE)
