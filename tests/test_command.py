from pathlib import Path
import pytest
from danube.__main__ import main

EXAMPLES = Path(__file__).parent.parent / 'examples'
BLOCK = 'a = sweep([(0, 0, 0), (0, 0, 10)], radius=5)\n'


@pytest.mark.parametrize('text, code', [
    (BLOCK, 0),
    (BLOCK + 'claim(a, "spans", axis="z", low=9, high=11)', 0),
    (BLOCK + 'claim(a, "spans", axis="z", low=20)', 1),
    (BLOCK + 'claim(a, "spans", axis="z", low=10)', 3),
    (BLOCK + 'claim(a, "spans", axis="z", low=10)\nclaim(a, "spans", axis="z", low=20)', 1),
    ('import os', 2),
])
def test_check_exit_codes(tmp_path, text, code):
    file = tmp_path / 'a.danube'
    file.write_text(text)
    assert main(['check', str(file)]) == code


def test_build_writes_an_obj(tmp_path):
    out = tmp_path / 'a.obj'
    assert main(['build', str(EXAMPLES / 'first.danube'), '-o', str(out)]) == 0
    lines = out.read_text().splitlines()
    points = sum(x.startswith('v ') for x in lines)
    used = [int(k) for x in lines if x.startswith('f ') for k in x.split()[1:]]
    assert points and min(used) == 1 and max(used) <= points


def test_a_missing_file_is_a_plain_message(capsys):
    assert main(['mark', 'nowhere.danube']) == 2
    assert 'nowhere.danube' in capsys.readouterr().err
