import numpy as np

SLACK = 1e-6
CHUNK = 20000


def corners(leaves):
    out = []
    for q in leaves:
        v, f = q.flat()[:2]
        v = np.asarray(v, float)
        out += [(v[p[0]], v[p[i]], v[p[i + 1]]) for p in f for i in range(1, len(p) - 1)]
    return np.array(out)


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def segment_gap(p, q, r, s):
    d, e, w = q - p, s - r, p - r
    a, b, c, m, n = dot(d, d), dot(d, e), dot(e, e), dot(d, w), dot(e, w)
    det = a*c - b*b
    ends = [(np.zeros_like(a), None), (np.ones_like(a), None), (None, np.zeros_like(a)), (None, np.ones_like(a))]
    best = np.full(a.shape, np.inf)
    with np.errstate(all='ignore'):
        s0, t0 = (b*n - c*m)/det, (a*n - b*m)/det
        free = (det > 1e-12*a*c) & (s0 >= 0) & (s0 <= 1) & (t0 >= 0) & (t0 <= 1)
        best = np.where(free, np.linalg.norm(w + s0[..., None]*d - t0[..., None]*e, axis=-1), best)
        for x, y in ends:
            if y is None:
                y = np.clip(np.nan_to_num((n + x*b)/c), 0, 1)
            else:
                x = np.clip(np.nan_to_num((y*b - m)/a), 0, 1)
            best = np.minimum(best, np.linalg.norm(w + x[..., None]*d - y[..., None]*e, axis=-1))
    return best


def point_gap(p, t):
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    with np.errstate(all='ignore'):
        n = n/size[:, None]
        within = np.all([dot(np.cross(k - j, p - j), n) >= 0 for j, k in ((a, b), (b, c), (c, a))], axis=0) & (size > 0)
        return np.where(within, np.abs(dot(p - a, n)), np.inf)


def pierces(p, q, t):
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    n = np.cross(b - a, c - a)
    with np.errstate(all='ignore'):
        k = dot(a - p, n)/dot(q - p, n)
        x = p + k[:, None]*(q - p)
        return (k >= 0) & (k <= 1) & np.all([dot(np.cross(h - g, x - g), n) >= 0 for g, h in ((a, b), (b, c), (c, a))], axis=0)


def pair_gap(s, t):
    best = np.full(len(s), np.inf)
    for i in range(3):
        best = np.minimum(best, np.minimum(point_gap(s[:, i], t), point_gap(t[:, i], s)))
        for one, two in ((s, t), (t, s)):
            best = np.where(pierces(one[:, i], one[:, (i + 1) % 3], two), 0, best)
        for j in range(3):
            best = np.minimum(best, segment_gap(s[:, i], s[:, (i + 1) % 3], t[:, j], t[:, (j + 1) % 3]))
    return best


def gap(a, b):
    low_a, high_a, low_b, high_b = a.min(1), a.max(1), b.min(1), b.max(1)
    best = np.inf
    pairs, floors = [], []
    for i in range(len(a)):
        floor = np.linalg.norm(np.maximum(0, np.maximum(low_a[i] - high_b, low_b - high_a[i])), axis=1)
        best = min(best, float(np.linalg.norm(b[:, 0] - a[i, 0], axis=1).min()))
        near = np.flatnonzero(floor <= best)
        pairs.append(np.stack([np.full(len(near), i), near], axis=1))
        floors.append(floor[near])
    pairs, floors = np.concatenate(pairs), np.concatenate(floors)
    order = np.argsort(floors, kind='stable')
    for start in range(0, len(order), CHUNK):
        some = order[start:start + CHUNK]
        if floors[some[0]] > best:
            break
        best = min(best, float(pair_gap(a[pairs[some, 0]], b[pairs[some, 1]]).min()))
    return best


def turns(p, t):
    a, b, c = (t[:, i] - p for i in range(3))
    x, y, z = (np.linalg.norm(k, axis=1) for k in (a, b, c))
    top = dot(a, np.cross(b, c))
    return float(2*np.arctan2(top, x*y*z + dot(a, b)*z + dot(b, c)*x + dot(c, a)*y).sum()/(4*np.pi))


def holds(fact, things):
    name, relation, other, limits = fact
    mine = things[name].solids()
    if relation == 'spans':
        along = corners(mine)[..., 'xyz'.index(limits['axis'])]
        size = along.max() - along.min()
        return bool(limits.get('low', 0) - SLACK <= size <= limits.get('high', np.inf) + SLACK)
    theirs = things[other].solids()
    a, b = corners([q for q in mine if q not in theirs]), corners([q for q in theirs if q not in mine or set(mine) == set(theirs)])
    if not len(a) or not len(b):
        return False
    if relation == 'inside':
        return gap(a, b) > SLACK and all(abs(turns(p, b)) > 0.5 for p in np.unique(a.reshape(-1, 3), axis=0))
    return gap(a, b) <= limits['within'] + SLACK if relation == 'touches' else gap(a, b) >= limits['by'] - SLACK
