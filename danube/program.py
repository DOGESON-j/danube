import sys
import numpy as np
from . import checks
from .claims import answer
from .language import DanubeError, Fail, Run, Scope, Stop, parse

EXPECTED = (Fail, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError, AttributeError, RecursionError, MemoryError, FloatingPointError, np.linalg.LinAlgError)


class Result:
    def __init__(self, things, names, run):
        self.things, self.names, self.steps, self.extra, self.claimed, self.loosest = things, names, run.steps, run.notes, run.claims, run.loosest

    def leaves(self):
        return [q for t in self.things for q in t.solids()]

    def meshes(self):
        return {q.path(): q.flat() for q in self.leaves()}

    def inspect(self):
        report = checks.inspect(self.things)
        report['notes'] += self.extra
        return report

    def claims(self):
        return [answer(c, self.loosest) for c in self.claimed]

    def look(self):
        return checks.second_look(self.things)


def build(text, folder='.', limits=None, detail=1):
    run, scope = Run(folder, limits, detail), Scope()
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 6000))
    try:
        with np.errstate(all='ignore'):
            run.body(run.first_read(parse(text)), scope)
            things = [t for t in run.frames[0] if not t.gone and t.home is None and t.holder is None]
            things = list({id(t): t for t in things}.values())
            seen = {}
            for t in things:
                t.name = t.name or 'part'
                seen[t.name] = seen.get(t.name, 0) + 1
                if seen[t.name] > 1:
                    t.name = f'{t.name}~{seen[t.name]}'
            for t in things:
                for w in t.whole():
                    w.path()
        return Result([t for t in things if any(q.part is not None for q in t.whole())], scope.own, run)
    except Stop:
        raise DanubeError(f'line {run.line}: return, break and continue need a def or a loop around them') from None
    except EXPECTED as e:
        where = getattr(e, 'where', [])
        first = getattr(e, 'at', None) or (where[0][0] if where else run.line)
        trail = ''.join(f', in {name} used on line {line}' for (_, name), line in zip(where, [w[0] for w in where[1:]] + [run.line]))
        error = DanubeError(f'line {first}: {e}{trail}')
        error.planned = isinstance(e, (Fail, ValueError, ZeroDivisionError, OverflowError))
        raise error from e


def save_obj(result, path):
    start = 1
    with open(path, 'w', encoding='utf-8') as out:
        for name, (v, f, *_) in result.meshes().items():
            out.write(f'o {name}\n')
            out.writelines(f'v {x!r} {y!r} {z!r}\n' for x, y, z in v.astype(float).tolist())
            out.writelines('f ' + ' '.join(str(int(k) + start) for k in q) + '\n' for q in f)
            start += len(v)


def save(result, path):
    if str(path).endswith('.obj'):
        return save_obj(result, path)
    pack = {}
    for i, (name, (v, f, *more)) in enumerate(result.meshes().items()):
        sizes = np.array([len(q) for q in f])
        pack.update({f'{i}.name': name, f'{i}.v': v, f'{i}.n': sizes, f'{i}.f': np.array([k for q in f for k in q])})
        pack.update({f'{i}.field.{k}': x for k, x in (more[0] if more else {}).items()})
    np.savez_compressed(path, **pack)
