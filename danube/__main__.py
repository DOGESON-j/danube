import argparse
import sys
from pathlib import Path
from . import DanubeError, __version__, build, fingerprint, save


def report(made):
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
    verdicts = {a.verdict for a in answers}
    return 1 if 'false' in verdicts else 3 if "can't tell" in verdicts else 0


def main(argv=None):
    top = argparse.ArgumentParser(prog='danube', description='Build and question Danube programs.')
    top.add_argument('--version', action='version', version=f'danube {__version__}')
    jobs = top.add_subparsers(dest='job', required=True)
    for name, text in {'build': 'build a program and report on it', 'check': 'answer the claims a program makes', 'mark': 'print the exact fingerprint of the result'}.items():
        job = jobs.add_parser(name, help=text)
        job.add_argument('file', type=Path)
        job.add_argument('--detail', type=float, default=1)
        if name == 'build':
            job.add_argument('-o', '--out', type=Path, help='a .obj or .npz file to write')
    asked = top.parse_args(argv)
    if asked.job == 'build' and asked.out and asked.out.suffix not in ('.obj', '.npz'):
        top.error('the output must end in .obj or .npz')
    try:
        made = build(asked.file.read_text(encoding='utf-8'), asked.file.resolve().parent, detail=asked.detail)
    except DanubeError as e:
        print(e.shown(), file=sys.stderr)
        return 2
    except (OSError, UnicodeDecodeError) as e:
        print(e, file=sys.stderr)
        return 2
    if asked.job == 'check':
        return check(made)
    if asked.job == 'mark':
        print(fingerprint(made.meshes()))
        return 0
    report(made)
    if asked.out:
        save(made, asked.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
