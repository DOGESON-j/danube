import pytest
from danube import DanubeError, build
from danube.__main__ import main

ROD = 'a = sweep([(0, 0, 0), (0, 0, 10)], radius=5)\n'
PYTHON = ('object', 'NoneType', 'ufunc', 'keyword', 'argument', 'positional', 'subscript', 'attribute', 'supported', 'Traceback', 'dtype', 'broadcast')


def faults(text, folder='.'):
    with pytest.raises(DanubeError) as e:
        build(text, folder)
    assert not [w for w in PYTHON for f in e.value.faults if w in f.text]
    return e.value.faults


@pytest.mark.parametrize('text, kind, line, column, source', [
    ('a = sweep([(0, 0, 0), (0, 0, 10)], radius=5\nb = 2', 'unreadable', 1, 10, '([(0, 0, 0), (0, 0, 10)], radius=5'),
    ('a = circle(sides=3, 5)', 'unreadable', 1, 22, ')'),
    ('a = sweeep(1)', 'unknown-name', 1, 5, 'sweeep'),
    ('a = sweep([(0, 0, 0), (0, 0, 10)], raduis=5)', 'unknown-setting', 1, 36, 'raduis=5'),
    ('a = sweep(\n  [(0, 0, 0), (0, 0, 10)],\n  radius=-5,\n)', 'wrong-value', 3, 3, 'radius=-5'),
    ('a = sweep([(0, 0, 0), (0, 0, 10)], None, "5")', 'wrong-value', 1, 42, '"5"'),
    ('a = "é", sweeep', 'unknown-name', 1, 10, 'sweeep'),
    (ROD + 'a.mvoe((1, 0, 0))', 'unknown-word', 2, 1, 'a.mvoe((1, 0, 0))'),
    (ROD + 'b = 1 + a', 'wrong-value', 2, 5, '1 + a'),
    ('a = [1, 2]\nb = 3 * a[5]', 'out-of-range', 2, 9, 'a[5]'),
    ('a = min(1, None)', 'wrong-value', 1, 5, 'min(1, None)'),
    ('a = len(3)', 'wrong-value', 1, 5, 'len(3)'),
    ('a = 1 < "b"', 'wrong-value', 1, 5, '1 < "b"'),
    ('a = -"b"', 'wrong-value', 1, 5, '-"b"'),
    ('a = ~3', 'not-danube', 1, 5, '~3'),
    ('a, b = 3', 'wrong-value', 1, 1, 'a, b = 3'),
    ('a = 1 / 0', 'impossible', 1, 5, '1 / 0'),
    ('a = circle()', 'missing-setting', 1, 5, 'circle()'),
    ('def f(x):\n    return x\na = f(1, 2)', 'too-many-settings', 3, 5, 'f(1, 2)'),
    ('def f(x):\n    return x\na = f(1, x=2)', 'given-twice', 3, 10, 'x=2'),
    ('a = 1\nreturn a', 'misplaced', 2, 1, 'return a'),
])
def test_an_error_names_its_kind_and_exact_place(text, kind, line, column, source):
    first = faults(text)[0]
    assert (first.kind, first.line, first.column, first.source) == (kind, line, column, source)


def test_an_error_says_what_was_wanted_what_came_and_what_is_close():
    wrong = faults('a = sweep([(0, 0, 0), (0, 0, 10)], radius="5")')[0].facts()
    assert (wrong['setting'], wrong['wanted'], wrong['got']) == ('radius', 'a number above zero', 'the word "5"')
    assert faults('a = sweeep(1)')[0].near == ('sweep',)


def test_every_mistake_that_can_be_seen_without_running_is_told_at_once():
    found = faults(ROD + 'if 1 > 2:\n    a.nonsense(3)\n    import os\nb = lathee(2)\nc = circle(rdius=2)\nlen = 3')
    assert [(f.kind, f.line) for f in found] == [('unknown-word', 3), ('not-danube', 4), ('unknown-name', 5), ('unknown-setting', 6), ('taken-name', 7)]


@pytest.mark.parametrize('text', [
    't = {"f": lambda x: x}\nb = t.f(3)',
    'def f(x, sweep=2):\n    return x * sweep\nb = f(1)',
    'if 1 > 2:\n    def f(x):\n        return x\nelse:\n    def f(x, y):\n        return x + y\nb = f(1, 2)',
    'a = [1]\na.append(2)\nb = circle(*[3, 5])\nfor i in range(3):\n    if i > 1:\n        break',
    'use("lib.danube")\nb = part(3)\nb.fine()\nc = lib_size + 1',
    'k = use("lib.danube")\nb = k.part(3)',
])
def test_what_can_only_be_known_by_running_is_not_refused_early(tmp_path, text):
    (tmp_path / 'lib.danube').write_text('lib_size = 3\ndef part(n):\n    return sweep([(0, 0, 0), (0, 0, n)], radius=1)\n')
    if 'b.fine' in text:
        assert [f.kind for f in faults(text, tmp_path)] == ['unknown-word']
    else:
        build(ROD + text if 'lib.danube' not in text else text, tmp_path)


def test_a_mistake_in_a_used_file_shows_that_file(tmp_path):
    (tmp_path / 'lib.danube').write_text('x = 1\ny = circlee(2)\nz = nowhere\n')
    found = faults('\n\nuse("lib.danube")', tmp_path)
    assert [(f.file, f.line, f.source, f.trail) for f in found] == [('lib.danube', 2, 'circlee', (('lib.danube', 3, None),)), ('lib.danube', 3, 'nowhere', (('lib.danube', 3, None),))]


def test_the_command_shows_the_marked_text(tmp_path, capsys):
    (tmp_path / 'a.danube').write_text('a = sweeep(1)')
    assert main(['build', str(tmp_path / 'a.danube')]) == 2
    assert capsys.readouterr().err == 'line 1: sweeep is not known here; did you mean sweep?\n    sweeep\n'


def test_a_repeated_mistake_is_explained_once():
    with pytest.raises(DanubeError) as e:
        build(ROD + 'a.grain(1)\na.grain(2)\na.grain(3)')
    assert len(e.value.faults) == 3
    assert e.value.shown().count('the words are') == 1 and 'also on line 3, 4' in e.value.shown()


def test_a_poor_guess_is_not_offered():
    assert faults(ROD + 'a.bite(1)')[0].near == ()


@pytest.mark.parametrize('call, file, line, source, trail', [
    ('k.late(5)', 'lib.danube', 9, '[1][x]', (('late', 2, None),)),
    ('k.through(lambda x: 1/0)', None, 2, '1/0', (('lambda', 12, 'lib.danube'), ('through', 2, None))),
    ('k.early()', 'lib.danube', 5, '1/0', (('early', 2, None),)),
    ('k.late(1/0)', None, 2, '1/0', ()),
])
def test_a_mistake_in_a_used_function_is_placed_in_the_file_it_is_in(tmp_path, call, file, line, source, trail):
    (tmp_path / 'lib.danube').write_text('\n\n\n\ndef early(x=1/0):\n    return x\n\ndef late(x):\n    return [1][x]\n\ndef through(rule):\n    return rule(1)\n')
    with pytest.raises(DanubeError) as caught:
        build('k = use("lib")\n' + call, tmp_path)
    got = caught.value.faults[0]
    assert (got.file, got.line, got.source, got.trail) == (file, line, source, trail)


def test_running_out_of_steps_in_a_used_function_is_a_plain_fault(tmp_path):
    (tmp_path / 'lib.danube').write_text('\n' * 20 + 'def long():\n    for i in range(9999):\n        x = i\n')
    with pytest.raises(DanubeError, match='runs too long') as caught:
        build('k = use("lib")\nk.long()', tmp_path, {'steps': 500})
    assert caught.value.faults[0].file == 'lib.danube' and caught.value.faults[0].line > 20
