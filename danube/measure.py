import numpy as np

PAIRS = 400_000_000
CLOSE = 20_000_000
BLOCK = 200_000


def dot(a, b):
    return (a * b).sum(-1)


def point_to_triangle(p, t):
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    n = np.cross(b - a, c - a)
    size = dot(n, n)
    flat = size > 0
    held = np.where(flat, dot(p - a, n) / np.where(flat, size, 1), 0)
    q = p - held[:, None] * n
    within = flat.copy()
    for x, y in ((a, b), (b, c), (c, a)):
        within &= dot(np.cross(y - x, q - x), n) >= 0
    edge = np.min([point_to_segment(p, x, y) for x, y in ((a, b), (b, c), (c, a))], 0)
    return np.where(within, np.abs(held) * np.sqrt(size), edge)


def on_segment(p, a, b):
    d = b - a
    size = d @ d
    return a + (min(1., max(0., (p - a) @ d / size)) if size > 0 else 0.) * d


def on_triangle(p, t):
    n = np.cross(t[1] - t[0], t[2] - t[0])
    size = n @ n
    if size > 0:
        q = p - (p - t[0]) @ n / size * n
        if all(np.cross(t[(k + 1) % 3] - t[k], q - t[k]) @ n >= 0 for k in range(3)):
            return q
    return min((on_segment(p, t[k], t[(k + 1) % 3]) for k in range(3)), key=lambda q: np.linalg.norm(p - q))


def meeting(s, t):
    found = [(p, on_triangle(p, t)) for p in s] + [(on_triangle(p, s), p) for p in t]
    for mine, theirs, turned in ((s, t, False), (t, s, True)):
        for k in range(3):
            a, b = mine[k], mine[(k + 1) % 3]
            if pierces(a[None], b[None], theirs[None])[0]:
                n = np.cross(theirs[1] - theirs[0], theirs[2] - theirs[0])
                x, y = (a - theirs[0]) @ n, (b - theirs[0]) @ n
                p = a + x / (x - y) * (b - a)
                return p, p
            for j in range(3):
                c, d = theirs[j], theirs[(j + 1) % 3]
                u, v, w = b - a, d - c, a - c
                size = (u @ u) * (v @ v) - (u @ v) ** 2
                if size > 1e-14 * (u @ u) * (v @ v):
                    p = a + min(1., max(0., ((u @ v) * (v @ w) - (v @ v) * (u @ w)) / size)) * u
                    q = on_segment(p, c, d)
                    found.append((q, p) if turned else (p, q))
    return min(found, key=lambda pair: np.linalg.norm(pair[0] - pair[1]))


def point_to_segment(p, a, b):
    d = b - a
    size = dot(d, d)
    t = np.clip(dot(p - a, d) / np.where(size > 0, size, 1), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * d, axis=1)


def segment_to_segment(a, b, c, d):
    ends = np.min([point_to_segment(a, c, d), point_to_segment(b, c, d), point_to_segment(c, a, b), point_to_segment(d, a, b)], 0)
    u, v, w = b - a, d - c, a - c
    uu, uv, vv, uw, vw = dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w)
    size = uu * vv - uv * uv
    skew = size > 1e-14 * uu * vv
    under = np.where(skew, size, 1)
    s, t = (uv * vw - vv * uw) / under, (uu * vw - uv * uw) / under
    good = skew & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    middle = np.linalg.norm(w + s[:, None] * u - t[:, None] * v, axis=1)
    return np.where(good, np.minimum(ends, middle), ends)


def pierces(a, b, t):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    x, y = dot(a - t[:, 0], n), dot(b - t[:, 0], n)
    apart = (x * y <= 0) & (x != y)
    p = a + (x / np.where(apart, x - y, 1))[:, None] * (b - a)
    for k in range(3):
        apart &= dot(np.cross(t[:, (k + 1) % 3] - t[:, k], p - t[:, k]), n) >= 0
    return apart


def triangle_to_triangle(s, t):
    out = np.full(len(s), np.inf)
    for k in range(3):
        out = np.minimum(out, point_to_triangle(s[:, k], t))
        out = np.minimum(out, point_to_triangle(t[:, k], s))
        for j in range(3):
            out = np.minimum(out, segment_to_segment(s[:, k], s[:, (k + 1) % 3], t[:, j], t[:, (j + 1) % 3]))
        out[pierces(s[:, k], s[:, (k + 1) % 3], t) | pierces(t[:, k], t[:, (k + 1) % 3], s)] = 0
    return out


def box_gap(low, high, low2, high2):
    return np.linalg.norm(np.maximum(0, np.maximum(low - high2, low2 - high)), axis=-1)


def first_guess(s, t):
    a, b = s.reshape(-1, 3), t.reshape(-1, 3)
    a, b = a[::max(1, len(a) // 1500)], b[::max(1, len(b) // 1500)]
    gaps = np.linalg.norm(a[:, None] - b[None], axis=2)
    i, j = np.unravel_index(np.argmin(gaps), gaps.shape)
    return float(gaps[i, j]), (a[i], b[j])


def distance(s, t):
    return (closest(s, t) or (None,))[0]


def closest(s, t):
    best, spots = first_guess(s, t)
    slack = 1e-9 * max(1, np.abs(s).max(), np.abs(t).max())
    s = s[box_gap(s.min(1), s.max(1), t.min((0, 1)), t.max((0, 1))) <= best + slack]
    t = t[box_gap(t.min(1), t.max(1), s.min((0, 1)), s.max((0, 1))) <= best + slack]
    if len(s) * len(t) > PAIRS:
        return None
    low, high = t.min(1), t.max(1)
    rows, cols, gaps, found = [], [], [], 0
    wide = max(1, 2_000_000 // len(t))
    for i in range(0, len(s), wide):
        part = s[i:i + wide]
        gap = box_gap(part.min(1)[:, None], part.max(1)[:, None], low[None], high[None])
        a, b = np.nonzero(gap <= best + slack)
        rows.append(a + i), cols.append(b), gaps.append(gap[a, b])
        found += len(a)
        if found > CLOSE:
            return None
    rows, cols, gaps = map(np.concatenate, (rows, cols, gaps))
    order = np.argsort(gaps, kind='stable')
    for i in range(0, len(order), BLOCK):
        some = order[i:i + BLOCK]
        if gaps[some[0]] > best + slack or best == 0:
            break
        far = triangle_to_triangle(s[rows[some]], t[cols[some]])
        k = int(np.argmin(far))
        if far[k] < best:
            best, spots = float(far[k]), meeting(s[rows[some[k]]], t[cols[some[k]]])
    return best, spots
