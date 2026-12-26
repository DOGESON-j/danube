import argparse
import json
import sys
from pathlib import Path
from . import DanubeError, __version__, build, examine, fingerprint, save, since
from .report import standing

EXITS = {'true': 0, 'no claims': 0, 'false': 1, 'refused': 2, "can't tell": 3}


def inspect(made):
    facts = made.inspect()
    for kind in ('problems', 'notes'):
        for line, name, text in facts.pop(kind)[:15]:
            print(f'{kind[:-1]}: line {line}: {name} {text}')
    print(', '.join(f'{k}: {v}' for k, v in facts.items()))


def check(made):
    answers = made.claims()
    for a in answers:
        size = '' if a.measured is None else f'; measured {a.measured:.6g}, give or take {a.error:.3g}'
        need = f'; must {"grow" if a.change > 0 else "shrink"} by {abs(a.change):.6g}' if a.change else ''
        print(f'line {a.line}: {a.verdict}: {a.claim}{size}{need}{"; " + a.why if a.why else ""}')
    if not answers:
        print('this program makes no claims')
    return EXITS[standing(answers)]


def packed(x):
    return json.dumps(x, ensure_ascii=False, separators=(',', ':'))


def report(asked, text, folder):
    old = json.loads(asked.since.read_text(encoding='utf-8')) if asked.since else None
    new = examine(text, folder, detail=asked.detail)
    shown = new if old is None else since(old, new)
    if asked.out:
        asked.out.write_text(packed(new) + '\n', encoding='utf-8')
        if old is None and 'parts' in new:
            shown = {**new, 'parts': [], 'left_out': len(new['parts'])}
    print(packed(shown))
    return EXITS[new['result']]


def main(argv=None):
    top = argparse.ArgumentParser(prog='danube', description='Build and question Danube programs.')
    top.add_argument('--version', action='version', version=f'danube {__version__}')
    jobs = top.add_subparsers(dest='job', required=True)
    for name, text in {'build': 'build a program and report on it', 'check': 'answer the claims a program makes', 'mark': 'print the exact fingerprint of the result', 'report': 'print everything known about the result, as JSON'}.items():
        job = jobs.add_parser(name, help=text)
        job.add_argument('file', type=Path)
        job.add_argument('--detail', type=float, default=1)
        if name == 'build':
            job.add_argument('-o', '--out', type=Path, help='a .obj or .npz file to write')
        if name == 'report':
            job.add_argument('-o', '--out', type=Path, help='a file to keep the whole report in; the parts are then counted, not printed')
            job.add_argument('--since', type=Path, help='an older whole report; only parts that differ from it are printed')
    asked = top.parse_args(argv)
    if asked.job == 'build' and asked.out and asked.out.suffix not in ('.obj', '.npz'):
        top.error('the output must end in .obj or .npz')
    try:
        text, folder = asked.file.read_text(encoding='utf-8'), asked.file.resolve().parent
        if asked.job == 'report':
            return report(asked, text, folder)
        made = build(text, folder, detail=asked.detail)
    except DanubeError as e:
        print(e.shown(), file=sys.stderr)
        return 2
    except (OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 2
    if asked.job == 'check':
        return check(made)
    if asked.job == 'mark':
        print(fingerprint(made.meshes()))
        return 0
    inspect(made)
    if asked.out:
        save(made, asked.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
