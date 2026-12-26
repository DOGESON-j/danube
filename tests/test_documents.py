import re
from pathlib import Path
import pytest
from danube import build
from danube.__main__ import main
from danube.language import Run

ROOT = Path(__file__).parent.parent
SPEC = (ROOT / 'spec' / 'LANGUAGE.md').read_text()
README = (ROOT / 'README.md').read_text()


def blocks(text, kind):
    return re.findall(rf'^```{kind}\n(.*?)^```', text, re.S | re.M)


@pytest.mark.parametrize('program', blocks(README, 'python danube') + blocks(SPEC, 'python danube'))
def test_every_shown_program_builds_and_its_claims_hold(program):
    answers = build(program).claims()
    assert answers and {a.verdict for a in answers} == {'true'}


def test_the_readme_python_runs():
    shown = blocks(README, 'python')
    assert len(shown) == 1
    exec(shown[0], {})


def test_the_first_readme_program_is_the_claims_example():
    assert blocks(README, 'python danube')[0] == (ROOT / 'examples' / 'claims.danube').read_text()


def test_the_readme_shows_what_check_really_prints(capsys):
    shown = re.search(r'^\$ danube check .*?(?=^```)', README, re.S | re.M).group()
    assert main(['check', str(ROOT / 'examples' / 'claims.danube')]) == 0
    assert shown.split('\n', 1)[1] == capsys.readouterr().out


def test_the_specification_names_every_word():
    run = Run('.')
    named = set(re.findall(r'`([a-z0-9]+)[`(]', SPEC))
    assert (set(run.words) | set(run.verbs)) - named - {'claim'} == set()
    assert '`claim(' in SPEC


def test_links_between_documents_work():
    for page in [*ROOT.glob('*.md'), *ROOT.glob('docs/*.md'), *ROOT.glob('spec/*.md')]:
        for link in re.findall(r'\]\((?!https?:)([^)#]+)\)', page.read_text()):
            assert (page.parent / link).exists(), f'{page.name}: {link}'
