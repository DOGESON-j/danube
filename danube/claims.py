from dataclasses import dataclass
import numpy as np
from . import checks, measure, shapes
from .things import Fail, Thing

RELATIONS = {'touches': ({'within'}, {'within'}, True), 'apart': ({'by'}, {'by'}, True), 'inside': (set(), set(), True), 'spans': ({'axis', 'low', 'high'}, {'axis'}, False)}
ROUNDING = 1e-6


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
    measured: float | None
    error: float
    why: str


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


def spans(claim, error):
    points = np.concatenate([triangles(q).reshape(-1, 3) for q in claim.thing.solids()])
    k = 'xyz'.index(claim.limits['axis'])
    size = float(np.ptp(points[:, k]))
    return judge(size - error, size + error, claim.limits.get('low'), claim.limits.get('high')), size, ''


def sides(claim):
    mine, theirs = claim.thing.solids(), claim.other.solids()
    if set(mine) <= set(theirs):
        return mine, [q for q in theirs if q not in mine]
    return [q for q in mine if q not in theirs], theirs


def nearest(mine, theirs):
    return measure.distance(*(np.concatenate([triangles(q) for q in side]) for side in (mine, theirs)))


def near(claim, error):
    gap = nearest(*sides(claim))
    if gap is None:
        return "can't tell", None, 'too many faces to measure'
    return judge(gap - error, gap + error, claim.limits.get('by'), claim.limits.get('within')), gap, ''


def inside(claim, error):
    mine, theirs = sides(claim)
    holders = [q for q in theirs if not shapes.borders([tuple(p) for p in q.flat()[1]])]
    if len(theirs) != 1 or not holders:
        return "can't tell", None, 'the outer thing must be one closed mesh'
    gap = nearest(mine, theirs)
    if gap is None:
        return "can't tell", None, 'too many faces to measure'
    starts = []
    for q in mine:
        v, f = q.flat()[:2]
        f = [tuple(p) for p in f]
        used = np.unique([i for p in f for i in p])
        starts.append(np.asarray(v, float)[np.unique(checks.islands(f, len(v))[used])])
    within = checks.inside(np.concatenate(starts), triangles(holders[0])).all()
    if gap <= error:
        return "can't tell" if gap or within else 'false', gap, 'the surfaces meet or nearly meet'
    return 'true' if within else 'false', gap, ''


def answer(claim, loosest):
    error = loosest * 2 + ROUNDING
    if gone(claim.thing) or claim.other is not None and gone(claim.other):
        return Answer(claim.line, claim.text(), "can't tell", None, error, 'a thing was removed later')
    if claim.other is not None and not all(sides(claim)):
        return Answer(claim.line, claim.text(), "can't tell", None, error, 'one thing is made only of parts of the other')
    measured = {'spans': spans, 'inside': inside}.get(claim.relation, near)(claim, error)
    return Answer(claim.line, claim.text(), *measured[:2], error, measured[2])
