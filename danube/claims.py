import math
from dataclasses import asdict, dataclass
import numpy as np
from . import checks, measure, shapes
from .things import Fail, Thing

RELATIONS = {'touches': ({'within'}, {'within'}, True), 'apart': ({'by'}, {'by'}, True), 'inside': (set(), set(), True), 'spans': ({'axis', 'low', 'high'}, {'axis'}, False)}
ROUNDING = 1e-9


def amount(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x >= 0


class Claim:
    def __init__(self, line, thing, relation, other, limits):
        if not isinstance(relation, str) or relation not in RELATIONS:
            raise Fail(f'claim: the relation must be one of {", ".join(RELATIONS)}')
        known, needed, pair = RELATIONS[relation]
        if not isinstance(thing, Thing) or pair != isinstance(other, Thing) or not pair and other is not None:
            raise Fail(f'claim: {relation} needs {"two things" if pair else "one thing"}')
        if set(limits) - known or needed - set(limits) or relation == 'spans' and len(limits) < 2:
            raise Fail(f'claim: {relation} needs ' + ('axis with low, high or both' if relation == 'spans' else ' and '.join(sorted(needed)) or 'no numbers'))
        if limits.get('axis', 'x') not in ('x', 'y', 'z') or not all(amount(x) for k, x in limits.items() if k != 'axis'):
            raise Fail('claim: axis must be "x", "y" or "z", and other limits must be numbers of zero or more')
        if thing is other:
            raise Fail('claim: a thing cannot be compared with itself')
        self.line, self.thing, self.relation, self.other, self.limits = line, thing, relation, other, limits

    def text(self):
        words = [self.thing.path(), self.relation] + ([self.other.path()] if self.other else []) + [f'{k} {x}' for k, x in self.limits.items()]
        return ' '.join(words)


@dataclass(frozen=True)
class Answer:
    line: int
    claim: str
    verdict: str
    measured: float | None = None
    error: float | None = None
    change: float | None = None
    between: tuple = ()
    why: str = ''

    def facts(self):
        return {k: x for k, x in asdict(self).items() if x not in (None, '', ())}


def triangles(q):
    v, f = q.flat()[:2]
    return np.asarray(v, float)[shapes.fans([tuple(p) for p in f])]


def gone(t):
    while t is not None:
        if t.gone:
            return True
        t = t.holder or t.home
    return False


def judge(low, high, least=None, most=None):
    if (least is None or low >= least) and (most is None or high <= most):
        return 'true'
    if least is not None and high < least or most is not None and low > most:
        return 'false'
    return "can't tell"


def change(size, least=None, most=None):
    return least - size if least is not None and size < least else most - size if most is not None and size > most else 0.


def points(q):
    return triangles(q).reshape(-1, 3)


def loosest(leaves):
    return max(leaves, key=lambda q: q.error)


def allowance(*groups):
    far = max(float(np.abs(points(q)).max()) for side in groups for q in side)
    return sum(loosest(side).error for side in groups) + ROUNDING * far


def doubt(error, *groups):
    worst = loosest([q for side in groups for q in side])
    if math.isinf(worst.error):
        return f'the formula used on {worst.path()}, made on line {worst.line}, cannot be measured between its points'
    if not worst.error:
        return 'the measurement is exactly at the limit'
    return f'the limit is closer to the measurement than the possible error; most of it comes from {worst.path()}, made on line {worst.line}, whose mesh may be {worst.error:.3g} from its shape'


def ranged(claim, size, error, spots, groups, least, most):
    verdict = judge(size - error, size + error, least, most)
    return Answer(claim.line, claim.text(), verdict, size, error, change(size, least, most), tuple(tuple(np.asarray(p, float).tolist()) for p in spots),
                  doubt(error, *groups) if verdict == "can't tell" else '')


def spans(claim):
    mine, k = claim.thing.solids(), 'xyz'.index(claim.limits['axis'])
    every = np.concatenate([points(q) for q in mine])
    low, high = every[np.argmin(every[:, k])], every[np.argmax(every[:, k])]
    return ranged(claim, float(high[k] - low[k]), allowance(mine, mine), (low, high), (mine,), claim.limits.get('low'), claim.limits.get('high'))


def sides(claim):
    mine, theirs = claim.thing.solids(), claim.other.solids()
    if set(mine) <= set(theirs):
        return mine, [q for q in theirs if q not in mine]
    return [q for q in mine if q not in theirs], theirs


def unknown(claim, why):
    return Answer(claim.line, claim.text(), "can't tell", why=why)


def closest(mine, theirs):
    return measure.closest(*(np.concatenate([triangles(q) for q in side]) for side in (mine, theirs)))


def near(claim):
    groups = sides(claim)
    found = closest(*groups)
    if found is None:
        return unknown(claim, 'too many faces to measure')
    return ranged(claim, found[0], allowance(*groups), found[1], groups, claim.limits.get('by'), claim.limits.get('within'))


def inside(claim):
    mine, theirs = groups = sides(claim)
    if len(theirs) != 1 or shapes.borders([tuple(p) for p in theirs[0].flat()[1]]):
        return unknown(claim, 'the outer thing must be one closed mesh')
    found = closest(mine, theirs)
    if found is None:
        return unknown(claim, 'too many faces to measure')
    starts = []
    for q in mine:
        v, f = q.flat()[:2]
        f = [tuple(p) for p in f]
        used = np.unique([i for p in f for i in p])
        starts.append(np.asarray(v, float)[np.unique(checks.islands(f, len(v))[used])])
    within = checks.inside(np.concatenate(starts), triangles(theirs[0])).all()
    gap, error, spots = found[0], allowance(*groups), tuple(tuple(np.asarray(p, float).tolist()) for p in found[1])
    if gap <= error:
        verdict, why = "can't tell" if gap or within else 'false', 'the surfaces meet or nearly meet'
    else:
        verdict, why = 'true' if within else 'false', '' if within else 'at least one piece lies outside'
    return Answer(claim.line, claim.text(), verdict, gap, error, None, spots, why)


def answer(claim):
    if gone(claim.thing) or claim.other is not None and gone(claim.other):
        return unknown(claim, 'a thing was removed later')
    if claim.other is not None and not all(sides(claim)):
        return unknown(claim, 'one thing is made only of parts of the other')
    return {'spans': spans, 'inside': inside}.get(claim.relation, near)(claim)
