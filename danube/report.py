import math
import numpy as np
from . import shapes
from .claims import answer
from .faults import DanubeError
from .fingerprint import fingerprint
from .program import build


def short(x):
    if isinstance(x, (list, tuple)):
        return [short(k) for k in x]
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return float(f'{x:.6g}') if math.isfinite(x) else None
    return x


def standing(answers):
    verdicts = {a.verdict for a in answers}
    return next((v for v in ('false', "can't tell", 'true') if v in verdicts), 'no claims')


def part(q):
    v, f, *more = q.flat()
    v, f = np.asarray(v), [tuple(map(int, p)) for p in f]
    used = v[np.unique([i for p in f for i in p])].astype(float)
    return {'name': q.path(), 'line': q.line, 'low': used.min(0).tolist(), 'high': used.max(0).tolist(), 'points': len(v), 'faces': len(f),
            'closed': not shapes.borders(f), 'error': q.error, 'mark': fingerprint({'': (v, f, *more)})[:16]}


def examine(text, folder='.', limits=None, detail=1):
    try:
        made = build(text, folder, limits, detail)
    except DanubeError as e:
        return {'result': 'refused', 'faults': [f.facts() for f in e.faults]}
    answers = [answer(c) for c in made.claimed]
    notes = [{'line': line, 'name': name, 'text': words} for line, name, words in made.extra]
    return short({'result': standing(answers), 'claims': [a.facts() for a in answers], 'notes': notes, 'parts': [part(q) for q in made.leaves()]})


def since(old, new):
    if 'result' not in old or 'since' in old:
        raise ValueError('the older report must be a whole one')
    if 'parts' not in new:
        return new
    was, now = ({p['name']: p['mark'] for p in r.get('parts', [])} for r in (old, new))
    fresh, changed = [n for n in now if n not in was], [n for n in now if n in was and now[n] != was[n]]
    told = {'same': len(now) - len(fresh) - len(changed), 'changed': changed, 'new': fresh, 'gone': [n for n in was if n not in now]}
    moved = {*fresh, *changed}
    return {**new, 'since': told, 'parts': [p for p in new['parts'] if p['name'] in moved]}
