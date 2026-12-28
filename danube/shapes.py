import math
from functools import lru_cache
import numpy as np


class Impossible(ValueError):
    pass


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def noise(p):
    return np.concatenate([noise_block(p[i:i + 8192]) for i in range(0, len(p), 8192)]) if len(p) > 8192 else noise_block(p)


def noise_block(p):
    near, far = [], []
    for k, prime in enumerate((374761393, 668265263, 2147483647)):
        base = np.floor(p[:, k])
        f = p[:, k] - base
        h = base.astype(np.int64) * prime
        near.append((h, h + prime))
        far.append(f * f * (3 - 2 * f))
    out = 0
    for z in (0, 1):
        level = 0
        for y in (0, 1):
            yz = near[1][y] + near[2][z]
            a, b = (scatter_bits(near[0][x] + yz) for x in (0, 1))
            row = a + (b - a) * far[0]
            level = level + row * (far[1] if y else 1 - far[1])
        out = out + level * (far[2] if z else 1 - far[2])
    return out / 32767.5 - 1


def scatter_bits(h):
    h = h & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
    return (h ^ (h >> 16)) & 0xffff


def rough(p, size):
    return noise(p / size) * .6 + noise(p / size * 2.3 + 17) * .28 + noise(p / size * 5.1 + 31) * .12


def grid(rows, cols, wrap_rows, wrap_cols):
    r = np.arange(rows if wrap_rows else rows - 1)
    c = np.arange(cols if wrap_cols else cols - 1)
    r, c = np.meshgrid(r, c, indexing='ij')
    r2, c2 = (r + 1) % rows, (c + 1) % cols
    return np.stack([r * cols + c, r2 * cols + c, r2 * cols + c2, r * cols + c2], -1).reshape(-1, 4)


def volume(v, f):
    tri = np.array([(q[0], q[i], q[i + 1]) for q in f for i in range(1, len(q) - 1)])
    a, b, c = (v[tri[:, i]] - v.mean(0) for i in range(3))
    return np.sum(a * np.cross(b, c)) / 6


def outward(v, f, closed=None):
    return v, [q[::-1] for q in f] if volume(v, closed or f) < 0 else f


def fans(faces):
    sizes = np.fromiter((len(q) for q in faces), int, len(faces))
    out = []
    for n in np.unique(sizes):
        q = np.array([faces[i] for i in np.flatnonzero(sizes == n)])
        for k in range(1, n - 1):
            out.append(q[:, [0, k, k + 1]])
    return np.vstack(out) if out else np.zeros((0, 3), int)


def normals(v, faces):
    t = fans(faces)
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    out = np.zeros_like(v, float)
    for k in range(3):
        for axis in range(3):
            out[:, axis] += np.bincount(t[:, k], n[:, axis], len(v))
    return unit(out)


def spline(points, closed=False, knots=None):
    p = np.asarray(points, float)
    if closed:
        p = np.vstack([p, p[:1]])
    h = np.linalg.norm(np.diff(p, axis=0), axis=1) if knots is None else np.diff(knots)
    if (h <= 0).any():
        raise Impossible('two neighbouring curve points are the same')
    t, n = np.concatenate([[0], np.cumsum(h)]), len(p)
    if n == 2:
        m = np.zeros_like(p)
    else:
        a, b = np.zeros((n, n)), np.zeros_like(p)
        slope = np.diff(p, axis=0) / h[:, None]
        for i in range(1, n - 1):
            a[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            b[i] = 6 * (slope[i] - slope[i - 1])
        if closed:
            a[0, 0], a[0, -1] = 1, -1
            a[-1, 0], a[-1, 1], a[-1, -2], a[-1, -1] = 2 * h[0], h[0], h[-1], 2 * h[-1]
            b[-1] = 6 * (slope[0] - slope[-1])
        elif n == 3:
            a[0, :2], a[-1, -2:] = (1, -1), (1, -1)
        else:
            a[0, :3] = h[1], -(h[0] + h[1]), h[0]
            a[-1, -3:] = h[-1], -(h[-2] + h[-1]), h[-2]
        m = np.linalg.solve(a, b)

    def at(u):
        u = np.asarray(u, float)
        i = np.clip(np.searchsorted(t, u, side='right') - 1, 0, n - 2)
        d, l, r = h[i][:, None], (t[i + 1] - u)[:, None], (u - t[i])[:, None]
        return m[i] * l ** 3 / (6 * d) + m[i + 1] * r ** 3 / (6 * d) + (p[i] / d - m[i] * d / 6) * l + (p[i + 1] / d - m[i + 1] * d / 6) * r
    return at, t


def bisect(nodes, wide, room):
    fresh = np.ones(len(nodes) - 1, bool)
    for _ in range(40):
        much = np.zeros(len(fresh))
        much[fresh] = wide(nodes[:-1][fresh], nodes[1:][fresh])
        if (much <= 1).all():
            return nodes
        parts = np.where(much > 1, np.ceil(np.clip(much, 1.01, 4)), 1).astype(int)
        room(int(parts.sum()))
        start = np.repeat(nodes[:-1], parts)
        along = np.arange(parts.sum()) - np.repeat(np.cumsum(parts) - parts, parts)
        nodes = np.append(start + np.repeat(np.diff(nodes) / parts, parts) * along, nodes[-1])
        fresh = np.repeat(parts > 1, parts)
        if np.diff(nodes).min() < (nodes[-1] - nodes[0]) * 1e-7:
            raise Impossible('the formula jumps or has an endless spike, so no mesh can follow it')
    return nodes


def off_line(p, a, b):
    d = b - a
    t = np.clip((((p - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-30)), 0, 1)
    return np.linalg.norm(p - a - t[..., None] * d, axis=-1)


def follow(rule, nodes, error, step, room):
    def wide(low, high):
        a, b = rule(low), rule(high)
        off = np.max([off_line(rule(low + (high - low) * k), a, b) for k in (.21, .5, .83)], 0)
        if not np.isfinite(off).all():
            raise Impossible('the formula has no value somewhere in its range')
        return np.maximum(np.sqrt(off / error), np.linalg.norm(b - a, axis=-1) / step)
    return bisect(np.asarray(nodes, float), wide, room)


def curve(points, error, step, room, closed=False):
    at, t = spline(points, closed)
    out = at(follow(at, t, error, step, room))
    return out[:-1] if closed else out


def steady(x, y):
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.concatenate([d[:1], d[:-1] * d[1:] * (h[:-1] + h[1:]) / (h[:-1] * d[:-1] + h[1:] * d[1:]), d[-1:]])

    def at(u):
        i = np.clip(np.searchsorted(x, u, side='right') - 1, 0, len(h) - 1)
        s = (u - x[i]) / h[i]
        return y[i] + h[i] * s * (m[i] + s * (3 * d[i] - 2 * m[i] - m[i + 1] + s * (m[i] + m[i + 1] - 2 * d[i])))
    return at


def through(curves, ring=False):
    parts = [spline(c) for c in curves]
    if len({len(t) for _, t in parts}) == 1:
        vs = np.mean([t / t[-1] for _, t in parts], 0)
        vs[-1] = 1
        ways = [steady(vs, t) for _, t in parts]
    else:
        vs, ways = np.linspace(0, 1, 9), []
        for at, t in parts:
            fine = np.unique(np.concatenate([np.linspace(a, b, 17) for a, b in zip(t, t[1:])]))
            along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(at(fine), axis=0), axis=1))])
            ways.append(lambda v, along=along / along[-1], fine=fine: np.interp(v, along, fine))

    def rows(v):
        return np.array([at(way(v)) for (at, _), way in zip(parts, ways)])
    some = rows(vs)
    ends = np.vstack([some, some[:1]]) if ring else some
    knots = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ends, axis=0), axis=2).mean(1))])
    if (np.diff(knots) <= 0).any():
        raise Impossible('two neighbouring curves are the same')

    def rule(u, v):
        r = rows(v)
        return spline(r.reshape(len(r), -1), ring, knots)[0](u).reshape(len(u), len(v), 3)
    return rule, knots, vs


def patch(rule, us, vs, error, step, room):
    part = error / 2.2
    for _ in range(12):
        def along(low, high, other, flip):
            side = np.unique(np.concatenate([other, (other[:-1] + other[1:]) / 2]))

            def get(x):
                p = rule(side, x).transpose(1, 0, 2) if flip else rule(x, side)
                if not np.isfinite(p).all():
                    raise Impossible('the formula has no value somewhere in its range')
                return p
            a, b = get(low), get(high)
            off = np.max([off_line(get(low + (high - low) * k), a, b).max(1) for k in (.21, .5, .83)], 0)
            return np.maximum(np.sqrt(off / part), np.linalg.norm(b - a, axis=-1).max(1) / step)
        us = bisect(us, lambda low, high: along(low, high, vs, False), lambda n: room(n * len(vs)))
        vs = bisect(vs, lambda low, high: along(low, high, us, True), lambda n: room(n * len(us)))
        p = rule(us, vs)
        middle = rule((us[:-1] + us[1:]) / 2, (vs[:-1] + vs[1:]) / 2)
        a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
        across = np.maximum(np.linalg.norm(c - a, axis=2), np.linalg.norm(d - b, axis=2))
        off = np.maximum(off_line(middle, a, c), off_line(middle, b, d)) * (across > 0)
        flat = np.maximum(np.linalg.norm(np.cross(c - a, d - b), axis=2), 1e-30)
        off = np.minimum(off, np.abs(((middle - (a + b + c + d) / 4) * np.cross(c - a, d - b)).sum(2)) / flat + np.linalg.norm(a - b + c - d, axis=2) / 4)
        bad = off > error
        if not bad.any():
            return p, us, vs
        us = np.sort(np.concatenate([us, (us[:-1] + us[1:])[bad.any(1)] / 2]))
        vs = np.sort(np.concatenate([vs, (vs[:-1] + vs[1:])[bad.any(0)] / 2]))
        room(len(us) * len(vs))
    raise Impossible(f'the mesh stays {off.max():.3g} mm away from the formula')


def zipped(p, near):
    n, m, _ = p.shape
    index = np.arange(n * m).reshape(n, m)
    parent = np.arange(n * m)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def same(x, y):
        for i, j in zip(x.tolist(), y.tolist()):
            i, j = find(i), find(j)
            parent[max(i, j)] = min(i, j)
    for g, h in ((p, index), (p.transpose(1, 0, 2), index.T)):
        for k in (0, -1):
            if np.linalg.norm(g[k] - g[k, :1], axis=1).max() < near:
                same(h[k], np.full(h.shape[1], h[k, 0]))
        for way in (1, -1):
            if np.linalg.norm(g[0] - g[-1, ::way], axis=1).max() < near:
                same(h[0], h[-1, ::way])
                break
    parent = np.array([find(i) for i in range(n * m)]) if (parent != np.arange(n * m)).any() else parent
    return squeeze(p.reshape(-1, 3), grid(n, m, False, False).tolist(), parent)


def squeeze(v, faces, index):
    if np.array_equal(index, np.arange(len(v))):
        return v, [tuple(q) for q in faces], True
    index, out = index.tolist(), []
    for q in faces:
        q = [index[i] for i in q]
        q = tuple(i for k, i in enumerate(q) if i != q[k - 1])
        if len(set(q)) > 2:
            out.append(q)
    used = np.unique([i for q in out for i in q])
    place = np.zeros(len(v), int)
    place[used] = np.arange(len(used))
    place = place.tolist()
    return v[used], [tuple(place[i] for i in q) for q in out], False


def surface(rule, us, vs, error, step, room, thickness=0):
    p, us, vs = patch(rule, us, vs, error, step, room)
    v, f, whole = zipped(p, error / 20)
    if thickness:
        v, f = shell(v, f, thickness)
    v, f = (v, f) if borders(f) else outward(v, f)
    return v, f, p.shape[:2] if whole else None


def borders(faces):
    seen = {}
    for q in faces:
        for a, b in zip(q, q[1:] + q[:1]):
            seen[a, b] = seen.get((a, b), 0) + 1
    return [e for e in seen if (e[1], e[0]) not in seen]


def stretch(before, after, faces):
    pair = edges_of(faces)[4]
    a, b = (np.linalg.norm(x[pair[:, 0]] - x[pair[:, 1]], axis=1) for x in (before, after))
    real = a > 0
    return max(1., float((b[real] / a[real]).max())) if real.any() else 1.


def lean(v, faces, error):
    if not error:
        return 0.
    t, n = fans(faces), normals(v, faces)
    corners = v[t]
    flat = unit(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]))
    short = np.linalg.norm(corners - np.roll(corners, 1, 1), axis=2).min(1)
    off = np.linalg.norm(n[t] - flat[:, None], axis=2).max(1)
    return float(np.minimum(off, 4 * error / np.maximum(short, 1e-300)).max())


def layers(v, f, error):
    n = len(v) // 2
    faces = [q for q in f if max(q) < n]
    far = float(np.linalg.norm(v[n:] - v[:n], axis=1).max())
    return error * stretch(v[:n], v[n:], faces) + far * lean(v[:n], faces, error)


def flatness(radius, sides):
    return radius * (1 - math.cos(math.pi / sides))


def sag(rows, ring):
    p = np.concatenate([rows[-1:], rows, rows[:2]]) if ring else rows
    if len(p) < 3:
        return 0.
    long = np.linalg.norm(np.diff(p, axis=0), axis=2)
    step = np.maximum(long.max(1), 1e-300)[:, None, None]
    bend = np.linalg.norm(2 * np.diff(np.diff(p, axis=0) / step, axis=0) / (step[:-1] + step[1:]), axis=2).max(1)
    return float((np.maximum(step[:-1], step[1:])[:, 0, 0] ** 2 * bend).max() / 8)


def skew(rows, ring, closed):
    p = np.concatenate([rows, rows[:1]]) if ring else rows
    p = np.concatenate([p, p[:, :1]], 1) if closed else p
    lift = p[1:, 1:] - p[1:, :-1] - p[:-1, 1:] + p[:-1, :-1]
    flat = unit(np.cross(p[1:, 1:] - p[:-1, :-1], p[1:, :-1] - p[:-1, 1:]))
    return float(np.abs((lift * flat).sum(2)).max()) / 4


def bulge(before, after, faces, again):
    t = fans(faces)
    pair = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1), axis=0)
    n = normals(before, faces)

    def middles(x):
        return np.concatenate([x[pair].mean(1), x[t].mean(1)])
    return float(np.linalg.norm(again(middles(before), unit(middles(n))) - middles(after), axis=1).max())


def shell(v, f, thickness):
    n = len(v)
    f = [tuple(map(int, q)) for q in f]
    inner = [tuple(i + n for i in q[::-1]) for q in f]
    return np.vstack([v, v - normals(v, f) * thickness]), f + inner + [(b, a, a + n, b + n) for a, b in borders(f)]


def sweep(path, outline, error, step, room, ring=False, scale=None, twist=0, smooth=True, closed=True):
    path = np.asarray(path, float)
    if smooth and len(path) > 2:
        at, t = spline(path, ring)
        nodes = follow(at, t, error, step, room)
        if scale is not None:
            wide, far = np.linalg.norm(outline, axis=1).max(), nodes[-1]
            nodes = follow(lambda t: np.column_stack([t, np.broadcast_to(np.asarray(scale(t / far), float), t.shape) * wide]), nodes, error, step, room)
        spine, s = at(nodes), nodes / nodes[-1]
        spine = spine[:-1] if ring else spine
    else:
        ends = np.vstack([path, path[:1]]) if ring else path
        spine = np.vstack([a + (b - a) * np.arange(k)[:, None] / k for a, b in zip(ends, ends[1:])
                           for k in [max(1, int(math.ceil(min(np.linalg.norm(b - a) / step, 1e7))))]] + ([] if ring else [path[-1:]]))
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.vstack([spine, spine[:1]]) if ring else spine, axis=0), axis=1))])
        s = far / far[-1]
        if scale is not None or twist:
            nodes = np.unique(np.concatenate([s, np.linspace(0, 1, 33)]))
            wide = np.linalg.norm(outline, axis=1).max()
            if scale is not None:
                nodes = follow(lambda t: np.column_stack([t * far[-1], np.broadcast_to(np.asarray(scale(t), float), t.shape) * wide]), nodes, error, step, room)
            loop = np.vstack([spine, spine[:1]]) if ring else spine
            spine = np.column_stack([np.interp(nodes, s, loop[:, k]) for k in range(3)])
            spine, s = spine[:-1] if ring else spine, nodes
    if twist:
        much = max(1, int(math.ceil(abs(twist) / 5 / (len(s) - 1))))
        nodes = np.unique(np.concatenate([np.linspace(a, b, much + 1) for a, b in zip(s, s[1:])]))
        loop = np.vstack([spine, spine[:1]]) if ring else spine
        spine = np.column_stack([np.interp(nodes, s, loop[:, k]) for k in range(3)])
        spine, s = spine[:-1] if ring else spine, nodes
    s = s[:-1] if ring else s
    n, m = len(spine), len(outline)
    room(n * m)
    before = np.roll(spine, 1, 0) if ring else np.vstack([2 * spine[0] - spine[1], spine[:-1]])
    after = np.roll(spine, -1, 0) if ring else np.vstack([spine[1:], 2 * spine[-1] - spine[-2]])
    come, go = unit(spine - before), unit(after - spine)
    if ((come * go).sum(1) < -.999).any():
        raise Impossible('the path doubles back on itself')
    t = unit(come + go)
    first = np.array([0., 0., 1.]) if abs(t[0, 2]) < .9 else np.array([1., 0., 0.])
    up = [unit(first - t[0] * (first @ t[0]))]
    for i in range(1, n):
        u = up[-1] - come[i] * (up[-1] @ come[i])
        u = unit(u) if np.linalg.norm(u) > 1e-9 else up[-1]
        up.append(unit(u - t[i] * (u @ t[i])))
    up = np.array(up)
    turn = np.radians(twist) * s
    if ring:
        last = unit(up[-1] - t[0] * (up[-1] @ t[0]))
        turn = turn - math.atan2(np.cross(up[0], last) @ t[0], up[0] @ last) * s
    side = np.cross(t, up)
    a = up * np.cos(turn)[:, None] + side * np.sin(turn)[:, None]
    b = np.cross(t, a)
    size = np.ones(n) if scale is None else np.broadcast_to(np.asarray(scale(s), float), (n,))
    if (size <= 0).any():
        raise Impossible('scale must stay above zero')
    o = np.asarray(outline, float)
    off = size[:, None, None] * (o[None, :, :1] * a[:, None] + o[None, :, 1:2] * b[:, None])
    bend = unit(go - come)
    stretch = 1 / np.maximum(np.sqrt((1 + (come * go).sum(1)) / 2), .3) - 1
    off = off + (off @ bend[:, :, None]) * (bend * stretch[:, None])[:, None]
    v = (spine[:, None] + off).reshape(-1, 3)
    f = [tuple(q) for q in grid(n, m, ring, closed).tolist()]
    if not closed:
        return v, f, (n, m)
    end = [] if ring else filled(o)
    ends = end + [tuple((n - 1) * m + i for i in q[::-1]) for q in end]
    v, f = outward(v, f + ends)
    return v, f, (n, m)


def lathe(profile, sides):
    p = np.array(profile, float)
    near = np.abs(p).max() * 1e-9
    p[p[:, 0] < near, 0] = 0
    p = p[np.concatenate([[True], np.abs(np.diff(p, axis=0)).max(1) > near])]
    ring = len(p) > 3 and np.abs(p[0] - p[-1]).max() < near
    p = p[:-1] if ring else p
    n, angle = len(p), np.arange(sides) / sides * 2 * np.pi
    v = np.stack([p[:, :1] * np.cos(angle), p[:, :1] * np.sin(angle), np.repeat(p[:, 1:], sides, 1)], -1).reshape(-1, 3)
    index = np.arange(n * sides)
    for r in np.flatnonzero(p[:, 0] == 0):
        index[r * sides:(r + 1) * sides] = r * sides
    ends = [] if ring else [list(range(sides)), list(range((n - 1) * sides, n * sides))[::-1]]
    f = grid(n, sides, ring, True).tolist() + ends
    v, f, _ = squeeze(v, f, index)
    if not f:
        raise Impossible('that makes an empty mesh')
    return outward(v, f)


def cut(v, faces, rule):
    v = np.asarray(v, float)

    def ask(p):
        d = np.broadcast_to(np.asarray(rule(*p.T), float), (len(p),))
        if not np.isfinite(d).all():
            raise Impossible('the formula has no value somewhere on the thing')
        return d
    keep = ask(v) < 0
    if keep.all() or not keep.any():
        return None
    held = keep.tolist()

    def turns(q):
        return sum(held[i] != held[j] for i, j in zip(q, q[1:] + q[:1]))
    todo = []
    for q in map(tuple, faces):
        todo += [q] if turns(q) <= 2 else [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]
    edges = {}
    for q in todo:
        for i, j in zip(q, q[1:] + q[:1]):
            if held[i] and not held[j]:
                edges.setdefault((i, j), len(edges))
            elif held[j] and not held[i]:
                edges.setdefault((j, i), len(edges))
    pairs = np.array(list(edges))
    a, b = v[pairs[:, 0]], v[pairs[:, 1]]
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    for _ in range(50):
        mid = (lo + hi) / 2
        on = ask(a + (b - a) * mid[:, None]) < 0
        lo, hi = np.where(on, mid, lo), np.where(on, hi, mid)
    part = (lo + hi) / 2
    ids = np.where(part < 1e-9, pairs[:, 0], np.where(part > 1 - 1e-9, pairs[:, 1], len(v) + np.arange(len(pairs)))).tolist()
    where = np.vstack([v, a + (b - a) * part[:, None]])
    out, rim = [], []
    for q in todo:
        if all(held[i] for i in q):
            out.append(q)
            continue
        new, crossed = [], []
        for i, j in zip(q, q[1:] + q[:1]):
            if held[i]:
                new.append(i)
            if held[i] != held[j]:
                k = ids[edges[(i, j) if held[i] else (j, i)]]
                new.append(k)
                crossed.append((k, held[i]))
        new = tuple(k for n, k in enumerate(new) if k != new[n - 1])
        if len(set(new)) > 2:
            out.append(new)
        if len(crossed) == 2 and crossed[0][0] != crossed[1][0]:
            start, end = (crossed[0][0], crossed[1][0]) if crossed[0][1] else (crossed[1][0], crossed[0][0])
            rim.append((start, end))
    if not out:
        return None
    used = np.unique([i for q in out for i in q])
    place = np.full(len(where), -1)
    place[used] = np.arange(len(used))
    mix = [(pairs, part)]
    v = where[used]
    rim = [(int(place[i]), int(place[j])) for i, j in rim if place[i] >= 0 and place[j] >= 0]
    place = place.tolist()
    ends = np.array(rim).reshape(-1, 2)
    middle = (v[ends[:, 0]] + v[ends[:, 1]]) / 2
    h = 1e-4
    grade = np.linalg.norm(np.column_stack([ask(middle + h * e) - ask(middle - h * e) for e in np.eye(3)]) / (2 * h), axis=1) if len(ends) else np.ones(1)
    miss = float((np.abs(ask(middle)) / np.maximum(grade, 1e-9)).max()) if len(ends) else 0.
    return v, [tuple(place[i] for i in q) for q in out], rim, miss, used, mix


def carry(field, used, mix):
    (pairs, part), = mix
    field = np.asarray(field, float)
    return np.vstack([field, field[pairs[:, 0]] + (field[pairs[:, 1]] - field[pairs[:, 0]]) * part[:, None]])[used]


def rings(edges):
    after = {}
    for a, b in edges:
        if a in after:
            raise Impossible('the cut edge touches itself, so it cannot be filled')
        after[a] = b
    out = []
    while after:
        first, k = next(iter(after.items()))
        ring = [first]
        del after[first]
        while k != first:
            ring.append(k)
            if k not in after:
                raise Impossible('the cut edge is not a closed ring, so it cannot be filled; the thing has open borders')
            k = after.pop(k)
        out.append(ring)
    return out


def cap(v, edges):
    loops = rings(edges)
    every = np.array([k for r in loops for k in r])
    centre = v[every].mean(0)
    _, _, axes = np.linalg.svd(v[every] - centre, full_matrices=False)
    normal = axes[2]
    size = np.ptp(v[every], axis=0).max()
    if np.abs((v[every] - centre) @ normal).max() > size * 1e-6 + 1e-9:
        raise Impossible('fill needs a flat cut; use a solid for a curved one')
    x, y = axes[0], np.cross(normal, axes[0])
    flat = np.column_stack([(v - centre) @ x, (v - centre) @ y])

    def area(r):
        p = flat[r]
        q = np.roll(p, -1, 0)
        return float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() / 2)

    def within(p, r):
        a, b = flat[r], np.roll(flat[r], -1, 0)
        hit = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
        rise = np.where(hit, b[:, 1] - a[:, 1], 1)
        return int((hit & (p[0] < (b[:, 0] - a[:, 0]) * (p[1] - a[:, 1]) / rise + a[:, 0])).sum()) % 2 == 1
    depth = [sum(within(flat[r[0]], s) for s in loops if s is not r) for r in loops]
    faces = []
    for r, d in zip(loops, depth):
        if d % 2:
            continue
        way = area(r) > 0
        poly = r if way else r[::-1]
        holes = [s for s, e in zip(loops, depth) if e == d + 1 and within(flat[s[0]], r)]
        holes = [s if area(s) < 0 else s[::-1] for s in holes]
        for s in sorted(holes, key=lambda s: -flat[s][:, 0].max()):
            poly = bridge(flat, poly, s)
        faces += [t if way else t[::-1] for t in clip(flat, poly)]
    return [t[::-1] for t in faces]


def turn(a, b, c):
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0])


def bridge(flat, poly, hole):
    at = int(np.argmax(flat[hole][:, 0]))
    m = flat[hole[at]]
    a, b = flat[poly], np.roll(flat[poly], -1, 0)
    hit = (np.minimum(a[:, 1], b[:, 1]) <= m[1]) & (np.maximum(a[:, 1], b[:, 1]) >= m[1]) & (a[:, 1] != b[:, 1])
    x = np.where(hit, a[:, 0] + (m[1] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(hit, b[:, 1] - a[:, 1], 1), np.inf)
    x = np.where(x >= m[0] - 1e-12, x, np.inf)
    k = int(np.argmin(x))
    if not np.isfinite(x[k]):
        raise Impossible('a hole in the cut lies outside its edge')
    n = len(poly)
    pick = k if a[k, 0] > b[k, 0] else (k + 1) % n
    spot, p = np.array([x[k], m[1]]), flat[poly[pick]]
    tri = [m, spot, p] if turn(m, spot, p) > 0 else [m, p, spot]
    q = flat[poly]
    inside = np.all([turn(tri[i], tri[(i + 1) % 3], q) >= -1e-12 for i in range(3)], 0) & (np.abs(q - p).max(1) > 1e-12)
    if inside.any():
        spots = np.flatnonzero(inside)
        d = q[spots] - m
        pick = int(spots[np.lexsort((np.hypot(*d.T), np.abs(d[:, 1]) / np.maximum(np.hypot(*d.T), 1e-12)))[0]])
    return poly[:pick + 1] + hole[at:] + hole[:at + 1] + poly[pick:]


def clip(flat, poly):
    poly, out, k, idle = list(poly), [], 0, 0
    while len(poly) > 3:
        n = len(poly)
        a, b, c = poly[k - 1], poly[k % n], poly[(k + 1) % n]
        p, tri = flat[poly], (flat[a], flat[b], flat[c])
        size = turn(*tri)
        ok = size > 0 or idle >= n and size >= -1e-9
        if ok and size > 0:
            near = np.all([turn(tri[i], tri[(i + 1) % 3], p) >= 0 for i in range(3)], 0)
            near &= np.min([np.abs(p - t).max(1) for t in tri], 0) > 0
            ok = not near.any()
        if ok:
            out.append((a, b, c))
            del poly[k % n]
            idle, k = 0, k % (n - 1)
        else:
            idle, k = idle + 1, (k + 1) % n
            if idle > 2 * n:
                raise Impossible('the cut edge crosses itself, so it cannot be filled')
    return out + [tuple(poly)]


def convex(p):
    way = np.roll(p, -1, 0) - p
    way = way[np.abs(way).max(1) > 0]
    after = np.roll(way, -1, 0)
    bend = np.arctan2(way[:, 0] * after[:, 1] - way[:, 1] * after[:, 0], (way * after).sum(1))
    return not ((bend > 1e-9).any() and (bend < -1e-9).any()) and abs(bend.sum()) < 3 * math.pi


def crosses(p):
    q = np.roll(p, -1, 0)
    for i in range(len(p) - 2):
        a, b, c, d = p[i], q[i], p[i + 2:], q[i + 2:]
        if ((turn(a, b, c) * turn(a, b, d) < -1e-24) & (turn(c, d, a) * turn(c, d, b) < -1e-24)).any():
            return True
    return False


def filled(outline):
    if convex(outline):
        return [tuple(range(len(outline)))]
    p = (outline - outline.min(0)) / np.ptp(outline, axis=0).max()
    if crosses(p):
        raise Impossible('the outline crosses itself, so its ends cannot be filled')
    q = np.roll(p, -1, 0)
    ahead = (p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum() > 0
    around = range(len(p)) if ahead else range(len(p))[::-1]
    return [t if ahead else t[::-1] for t in clip(p, around)]


def edges_of(faces):
    sizes = np.fromiter((len(q) for q in faces), int, len(faces))
    a = np.fromiter((i for q in faces for i in q), int, sizes.sum())
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    after = np.arange(len(a)) + 1
    after[start + sizes - 1] = start
    before = np.empty_like(after)
    before[after] = np.arange(len(a))
    b = a[after]
    face = np.repeat(np.arange(len(faces)), sizes)
    pair, eid, count = np.unique(np.column_stack([np.minimum(a, b), np.maximum(a, b)]), axis=0, return_inverse=True, return_counts=True)
    return sizes, a, before, face, pair, eid.reshape(-1), count


def total(index, values, n):
    return np.column_stack([np.bincount(index, values[:, k], n) for k in range(3)])


def subdivide(v, faces, crease=None, sharp=None):
    sizes, a, before, face, pair, eid, count = edges_of(faces)
    n, e, k = len(v), len(pair), len(faces)
    middle = total(face, v[a], k) / sizes[:, None]
    after = np.empty_like(before)
    after[before] = np.arange(len(a))
    normal = unit(total(face, np.cross(v[a] - middle[face], v[a[after]] - middle[face]), k))
    hard = count != 2
    if sharp is not None:
        hard |= np.isin(pair[:, 0] * n + pair[:, 1], sharp)
    elif crease is not None:
        join = np.linalg.norm(total(eid, normal[face], e), axis=1)
        hard |= join < 2 * math.cos(math.radians(crease) / 2)
    mid = (v[pair[:, 0]] + v[pair[:, 1]]) / 2
    ep = np.where(hard[:, None], mid, (mid + total(eid, middle[face], e) / np.maximum(count, 1)[:, None]) / 2)
    ends, other = np.concatenate([pair[:, 0], pair[:, 1]]), np.concatenate([pair[:, 1], pair[:, 0]])
    valence = np.maximum(np.bincount(ends, minlength=n), 1)[:, None]
    around = np.maximum(np.bincount(a, minlength=n), 1)[:, None]
    soft = (total(a, middle[face], n) / around + 2 * total(ends, np.vstack([mid, mid]), n) / valence + (valence - 3) * v) / valence
    held = np.concatenate([hard, hard])
    h = np.bincount(ends[held], minlength=n)[:, None]
    line = (6 * v + total(ends[held], v[other[held]], n)) / 8
    used = np.bincount(a, minlength=n)[:, None] > 0
    vp = np.where(~used | (h > 2), v, np.where(h == 2, line, soft))
    f = np.column_stack([a, n + eid, n + e + face, n + eid[before]])
    new = np.concatenate([np.column_stack([pair[hard, s], n + np.flatnonzero(hard)]) for s in (0, 1)])
    size = n + e + k
    return np.vstack([vp, ep, middle]), [tuple(q) for q in f.tolist()], new[:, 0] * size + new[:, 1]


def smooth(v, faces, times, crease):
    sharp = None
    for _ in range(times):
        v, faces, sharp = subdivide(np.asarray(v, float), faces, crease, sharp)
    return v, faces


CORNERS = ((1, 1), (0, 1), (0, 0), (1, 0))


def spot_of(axis, along, u, w):
    c = [0, 0, 0]
    c[axis], c[(axis + 1) % 3], c[(axis + 2) % 3] = along, u, w
    return c[0] * 4 + c[1] * 2 + c[2]


ENDS = {frozenset((spot_of(k, 0, *c), spot_of(k, 1, *c))): k * 4 + slot for k in range(3) for slot, c in enumerate(CORNERS)}
SIDES = [[spot_of(k, far, u, w) for u, w in ((0, 0), (1, 0), (1, 1), (0, 1))] for k in range(3) for far in (0, 1)]
AROUND = np.array([[ENDS[frozenset((ring[i], ring[(i + 1) % 4]))] for i in range(4)] for ring in SIDES])


@lru_cache(None)
def sheet(kind, turned):
    group = list(range(12))
    for side, ring in enumerate(SIDES):
        edges, split = AROUND[side].tolist(), [(kind >> ring[i] ^ kind >> ring[(i + 1) % 4]) & 1 for i in range(4)]
        if all(split):
            pairs = [(edges[i - 1], edges[i]) for i in range(4) if (kind >> ring[i] ^ turned >> side) & 1]
        else:
            pairs = [tuple(e for e, k in zip(edges, split) if k)] if any(split) else []
        for a, b in pairs:
            a, b = group[a], group[b]
            group = [a if g == b else g for g in group]
    return group


def groups(kind, turned):
    both, back = np.unique(kind * 64 + turned, return_inverse=True)
    return np.array([sheet(k >> 6, k & 63) for k in both.tolist()]).reshape(-1, 12)[back.ravel()]


def parted(s):
    kind = sum(s[i >> 2:s.shape[0] - 1 + (i >> 2), (i >> 1 & 1):s.shape[1] - 1 + (i >> 1 & 1), (i & 1):s.shape[2] - 1 + (i & 1)].astype(np.int32) << i for i in range(8))
    turned, faces = np.zeros(kind.shape, int), []
    for k in range(3):
        c = np.moveaxis(s, k, 0)
        a, b, d, e = c[1:-1, :-1, :-1], c[1:-1, 1:, :-1], c[1:-1, 1:, 1:], c[1:-1, :-1, 1:]
        at = np.argwhere((a == d) & (b == e) & (a != b))
        here = np.empty_like(at)
        here[:, k], rest = at[:, 0], [i for i in range(3) if i != k]
        here[:, rest[0]], here[:, rest[1]] = at[:, 1], at[:, 2]
        there = here.copy()
        there[:, k] += 1
        faces.append((k, tuple(here.T), tuple(there.T)))
    for _ in range(8):
        found = False
        for k, here, there in faces:
            joined = turned[here] >> k * 2 + 1 & 1 == 0
            for spot, side in ((here, k * 2 + 1), (there, k * 2)):
                g = groups(kind[spot], turned[spot])[:, AROUND[side]]
                joined &= (g == g[:, :1]).all(1)
            if joined.any():
                found = True
                np.bitwise_or.at(turned, tuple(x[joined] for x in here), 1 << k * 2 + 1)
                np.bitwise_or.at(turned, tuple(x[joined] for x in there), 1 << k * 2)
        if not found:
            break
    return kind, turned


def settle(v, way, ask, reach, looks=8):
    d = ask(v)
    start, best = d < 0, np.full(len(v), np.inf)
    lo, hi = np.zeros(len(v)), np.zeros(len(v))
    for k in range(1, looks + 1):
        for side in (1, -1):
            open_ = np.flatnonzero(~np.isfinite(best) & (d != 0))
            if not len(open_):
                break
            t = side * reach * k / looks
            hit = open_[(ask(v[open_] + way[open_] * t) < 0) != start[open_]]
            best[hit], lo[hit], hi[hit] = abs(t), side * reach * (k - 1) / looks, t
    on = np.flatnonzero(np.isfinite(best))
    if len(on):
        low, high = lo[on], hi[on]
        for _ in range(24):
            mid = (low + high) / 2
            same = (ask(v[on] + way[on] * mid[:, None]) < 0) == start[on]
            low, high = np.where(same, mid, low), np.where(same, high, mid)
        v = v.copy()
        v[on] += way[on] * ((low + high) / 2)[:, None]
    return v


def away(p, ask, slope):
    return np.abs(ask(p)) / np.maximum(np.linalg.norm(slope(p), axis=1), 1e-9)


SAFE = 0.7


def refine(v, faces, ask, slope, error, reach, room, rounds=5):
    v = settle(v, normals(v, faces), ask, reach / 2)
    for k in range(rounds + 1):
        sizes, a, before, face, pair, eid, _ = edges_of(faces)
        middle = total(face, v[a], len(faces)) / sizes[:, None]
        half = (v[pair[:, 0]] + v[pair[:, 1]]) / 2
        off, side = away(middle, ask, slope), away(half, ask, slope)
        bad = (off > error) | (np.bincount(face, side[eid] > error, len(faces)) > 0)
        miss = max(float(np.quantile(off, .999)), float(np.quantile(side, .999)))
        if k == rounds or not bad.any():
            break
        flat = total(face, np.cross(v[a] - middle[face], v[a[before]] - middle[face]), len(faces))
        lean = unit(total(eid, unit(flat)[face], len(pair)))
        split = np.zeros(len(pair), bool)
        split[eid[bad[face]]] = True
        n, spot, core = len(v), np.cumsum(split) - 1, np.cumsum(bad) - 1
        room(n + split.sum() + bad.sum())
        core = core + n + split.sum()
        v = np.vstack([v, settle(np.vstack([half[split], middle[bad]]), np.vstack([lean[split], unit(flat)[bad]]), ask, reach)])
        inside = bad[face]
        out = np.column_stack([a, n + spot[eid], core[face], n + spot[eid[before]]])[inside].tolist()
        rest = {}
        for f, i, cut, m in zip(face[~inside].tolist(), a[~inside].tolist(), split[eid[~inside]].tolist(), (n + spot[eid[~inside]]).tolist()):
            rest.setdefault(f, []).extend((i, m) if cut else (i,))
        faces = [tuple(q) for q in out] + [tuple(q) for q in rest.values()]
    many = [q for q in faces if len(q) > 4]
    if many:
        n, way = len(v), normals(v, faces)
        v = np.vstack([v, settle(np.array([v[list(q)].mean(0) for q in many]), unit(np.array([way[list(q)].sum(0) for q in many])), ask, reach)])
        faces = [q for q in faces if len(q) <= 4] + [(i, j, n + k) for k, q in enumerate(many) for i, j in zip(q, q[1:] + q[:1])]
    return v, faces, miss


def solid(rule, low, high, cell, error=None, room=lambda n: None):
    low, high = np.array(low, float), np.array(high, float)
    n = np.ceil((high - low) / cell).astype(int) + 1
    axes = [low[k] + np.arange(n[k]) * cell for k in range(3)]

    def ask(p):
        d = np.broadcast_to(np.asarray(rule(*p.T), float), (len(p),))
        if not np.isfinite(d).all():
            raise Impossible('the formula has no value somewhere in its box')
        return d
    y, z = (k.ravel() for k in np.meshgrid(axes[1], axes[2], indexing='ij'))
    s = np.array([ask(np.column_stack([np.full(len(y), x), y, z])) < 0 for x in axes[0]]).reshape(n)
    if not s.any():
        raise Impossible('the solid is empty inside its box')
    if any(np.take(s, i, axis=k).any() for k in range(3) for i in (0, -1)):
        raise Impossible('the solid is cut off by its box; make low and high larger')
    spots, axis, starts = [], [], []
    for k in range(3):
        a, b = [slice(None)] * 3, [slice(None)] * 3
        a[k], b[k] = slice(None, -1), slice(1, None)
        spot = np.argwhere(s[tuple(a)] != s[tuple(b)])
        spots.append(spot)
        axis.append(np.full(len(spot), k))
        starts.append(s[tuple(a)][tuple(spot.T)])
    spot, axis, start = np.vstack(spots), np.concatenate(axis), np.concatenate(starts)
    a = low + spot * cell
    way = np.eye(3)[axis] * cell
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    for _ in range(26):
        mid = (lo + hi) / 2
        same = (ask(a + way * mid[:, None]) < 0) == start
        lo, hi = np.where(same, mid, lo), np.where(same, hi, mid)
    p = a + way * ((lo + hi) / 2)[:, None]

    def slope(p, h):
        return np.column_stack([ask(p + h * e) - ask(p - h * e) for e in np.eye(3)]) / (2 * h)
    normal = unit(slope(p, cell * 1e-4))
    span = n - 1
    owner, edge = [], []
    kind, turned = parted(s)
    for slot, (u, w) in enumerate(CORNERS):
        c = spot.copy()
        rows = np.arange(len(c))
        c[rows, (axis + 1) % 3] -= u
        c[rows, (axis + 2) % 3] -= w
        owner.append(((c[:, 0] * span[1] + c[:, 1]) * span[2] + c[:, 2]) * 12 + groups(kind[tuple(c.T)], turned[tuple(c.T)])[rows, axis * 4 + slot])
        edge.append(rows)
    owner = np.array(owner)
    cells, place = np.unique(owner, return_inverse=True)
    place = place.reshape(owner.shape)
    flat, rows = place.ravel(), np.concatenate(edge)
    count = np.bincount(flat, minlength=len(cells))
    middle = np.column_stack([np.bincount(flat, p[rows, k], len(cells)) for k in range(3)]) / count[:, None]
    nn, d = normal[rows], ((p[rows] - middle[flat]) * normal[rows]).sum(1)
    ata = np.array([[np.bincount(flat, nn[:, i] * nn[:, j], len(cells)) for j in range(3)] for i in range(3)]).transpose(2, 0, 1)
    atb = np.column_stack([np.bincount(flat, nn[:, k] * d, len(cells)) for k in range(3)])
    cells = cells // 12
    size, axes3 = np.linalg.eigh(ata)
    keep = np.where(size > size[:, -1:] * .02, 1 / np.maximum(size, 1e-12), 0)
    move = np.einsum('nij,nj,nkj,nk->ni', axes3, keep, axes3, atb)
    corner = low + np.column_stack([cells // (span[1] * span[2]), cells // span[2] % span[1], cells % span[2]]) * cell
    v = np.clip(middle + move, corner, corner + cell)
    q = place.T.copy()
    q[~start] = q[~start][:, ::-1]
    faces = [tuple(k) for k in q.tolist()]

    def grade(p):
        return slope(p, cell * 1e-4)
    if error is None:
        return v, faces, float(np.quantile(away(v[q].mean(1), ask, grade), .999))
    return refine(v, faces, ask, grade, error * SAFE, cell, room)
