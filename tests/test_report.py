import json
import pytest
from danube import build, examine, fingerprint, since
from danube.__main__ import main

TWO = 'post = sweep([(0, 0, 0), (0, 0, {tall})], radius=5)\nball = lathe([(20 + 0*i, i) for i in range(3)], sides=8)\n'


def test_a_report_says_what_was_built_and_what_would_fix_a_claim():
    got = examine(TWO.format(tall=10) + 'claim(post, "spans", axis="z", low=12)')
    assert got['result'] == 'false'
    claim, post = got['claims'][0], got['parts'][0]
    assert claim['change'] == 2 and claim['line'] == 3 and len(claim['between']) == 2
    assert post['name'] == 'post' and post['line'] == 1 and post['high'][2] - post['low'][2] == 10 and post['closed']


@pytest.mark.parametrize('text', ['import os', 'x = (', 'sweep()', 'a = b\nc = d', 'x = 1/0', 'return 3', ''])
def test_a_report_never_raises_for_a_mistake_in_a_program(text):
    got = examine(text)
    assert json.loads(json.dumps(got, allow_nan=False)) == got
    assert got['result'] == ('refused' if text else 'no claims') and bool(got.get('faults')) == bool(text)


def test_an_error_without_limit_is_still_json():
    text = 't = lathe([(10, 0), (10, 9)], error=.5)\nseen = []\ndef rule(x, y, z):\n    seen.append(1)\n    return (x*2, y, z)\nt.warp(rule)\nclaim(t, "spans", axis="x", low=1)'
    got = examine(text)
    assert got['parts'][0]['error'] is None and 'cannot be measured' in got['claims'][0]['why']
    json.dumps(got, allow_nan=False)


def test_since_shows_only_what_moved():
    old, new = (examine(TWO.format(tall=k) + more) for k, more in ((10, 'a = post.copy()\na.move((50, 0, 0))'), (11, 'b = ball.copy()\nb.move((90, 0, 0))')))
    got = since(old, new)
    assert got['since'] == {'same': 1, 'changed': ['post'], 'new': ['b'], 'gone': ['a']}
    assert sorted(p['name'] for p in got['parts']) == ['b', 'post']
    assert since(new, new)['parts'] == []
    with pytest.raises(ValueError):
        since(got, new)


def test_a_report_does_not_touch_the_result():
    text = TWO.format(tall=10)
    before = fingerprint(build(text).meshes())
    examine(text)
    assert fingerprint(build(text).meshes()) == before


def test_the_command_keeps_a_whole_report_and_prints_what_changed(tmp_path, capsys):
    file, kept = tmp_path / 'a.danube', tmp_path / 'a.json'
    file.write_text(TWO.format(tall=10))
    assert main(['report', str(file), '-o', str(kept)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown['parts'] == [] and shown['left_out'] == 2
    file.write_text(TWO.format(tall=12) + 'claim(post, "spans", axis="z", low=20)')
    assert main(['report', str(file), '--since', str(kept), '-o', str(kept)]) == 1
    assert json.loads(capsys.readouterr().out)['since']['changed'] == ['post']
    assert len(json.loads(kept.read_text())['parts']) == 2
    file.write_text('import os')
    assert main(['report', str(file)]) == 2
    kept.write_text('not a report')
    assert main(['report', str(file), '--since', str(kept)]) == 2
    kept.write_text('[]')
    assert main(['report', str(file), '--since', str(kept)]) == 2
