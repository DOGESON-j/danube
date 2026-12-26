import numpy as np
from . import shapes


def samples(tri, cell):
    long = np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).max(1)
    n = np.maximum(1, np.ceil(long / cell)).astype(int)
    for k in np.unique(n):
        rows = np.flatnonzero(n == k)
        i, j = np.array([(i, j) for i in range(k + 1) for j in range(k + 1 - i)]).T / k
        for some in np.array_split(rows, max(1, len(rows) * len(i) // 2_000_000)):
            t = tri[some]
            yield some, t[:, None, 0] + i[None, :, None] * (t[:, None, 1] - t[:, None, 0]) + j[None, :, None] * (t[:, None, 2] - t[:, None, 0])


def touching(tris, owner, low, cell, count):
    codes = []
    span = np.ceil((tris.max((0, 1)) - low) / cell).astype(np.int64) + 3
    if float(np.prod(span.astype(float))) * count > 9e18:
        raise shapes.Impossible('the scene is too large for the contact check')
    for rows, p in samples(tris, cell):
        c = np.floor((p - low) / cell).astype(np.int64) + 1
        code = ((c[..., 0] * span[1] + c[..., 1]) * span[2] + c[..., 2]) * count + owner[rows][:, None]
        codes.append(np.unique(code))
    codes = np.unique(np.concatenate(codes))
    cells, who = codes // count, codes % count
    pairs = []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                step = (a * span[1] + b) * span[2] + c
                if step < 0:
                    continue
                first, last = np.searchsorted(cells, cells + step), np.searchsorted(cells, cells + step, side='right')
                much = last - first
                left = np.repeat(np.arange(len(cells)), much)
                right = np.arange(len(left)) - np.repeat(np.cumsum(much) - much, much) + np.repeat(first, much)
                x, y = who[left], who[right]
                keep = x != y
                pairs.append(np.unique(np.minimum(x, y)[keep] * count + np.maximum(x, y)[keep]))
    pairs = np.unique(np.concatenate(pairs))
    return [(int(p // count), int(p % count)) for p in pairs]


def islands(faces, n):
    parent = np.arange(n)
    a = np.array([q[0] for q in faces for _ in q[1:]])
    b = np.array([i for q in faces for i in q[1:]])
    while True:
        x, y = parent[a], parent[b]
        if (x == y).all():
            return parent
        np.minimum.at(parent, np.maximum(x, y), np.minimum(x, y))
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]


def inside(points, tri):
    way = shapes.unit(np.array([.0213, .0371, 1.]))
    a, e, g = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    h = np.cross(way, g)
    det = (e * h).sum(1)
    good = np.abs(det) > 1e-12
    a, e, g, h, det = a[good], e[good], g[good], h[good], det[good]
    out = []
    for p in points:
        s = p - a
        u = (s * h).sum(1) / det
        q = np.cross(s, e)
        w = (q @ way) / det
        out.append(((u >= 0) & (w >= 0) & (u + w <= 1) & ((q * g).sum(1) / det > 0)).sum() % 2 == 1)
    return np.array(out)


def doubled(v, a, face, sizes):
    some = np.column_stack([np.bincount(face, w, len(sizes)) for w in [*v[a].T, *(v[a] ** 2).T]])
    spread = some[:, 3:] / sizes[:, None] - (some[:, :3] / sizes[:, None]) ** 2
    marks = np.rint(some[spread.sum(1) > 1e-6] * 1e4).astype(np.int64)
    odd = np.array([-7046029254386353131, -4658895280553007687, -7723592293110705685, 1609587929392839161, 2870177450012600261, 6614235796240398543])
    return len(marks) - len(np.unique((marks * odd).sum(1)))


def inspect(things, finest=2.0):
    leaves = [q for t in things for q in t.solids()]
    problems, notes = [], []
    tris, boxes, closed = [], [], []
    quads = faces = 0

    def say(where, q, text):
        where.append((q.line, q.path(), text))

    for q in leaves:
        v, f = q.flat()[:2]
        f = [tuple(p) for p in f]
        v = np.asarray(v, float)
        tri = v[shapes.fans(f)]
        tris.append(tri)
        boxes.append((v.min(0), v.max(0)))
        faces += len(f)
        quads += sum(len(p) == 4 for p in f)
        sizes, a, before, face, pair, eid, count = shapes.edges_of(f)
        after = np.empty_like(before)
        after[before] = np.arange(len(a))
        closed.append(bool((count == 2).all()))
        if (count > 2).any():
            say(problems, q, f'{int((count > 2).sum())} edges are shared by more than two faces')
        ways = np.bincount(eid, np.where(a < a[after], 1, -1))
        flips = int(((count == 2) & (ways != 0)).sum())
        if flips:
            say(problems, q, f'{flips} edges have neighbouring faces that point opposite ways')
        if (count == 1).any():
            say(notes, q, f'is open, with {int((count == 1).sum())} border edges')
        if closed[-1]:
            part = islands(f, len(v))
            fan = shapes.fans(f)
            size = np.bincount(part[fan[:, 0]], np.einsum('ij,ij->i', tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6, len(v))
            bad = int((size < -1e-6).sum())
            if bad and not flips:
                say(problems if size.sum() < 0 else notes, q, f'{bad} closed pieces are inside out')
        twice = doubled(v, a, face, sizes)
        if twice:
            say(problems, q, f'{twice} faces lie exactly on top of others, like a wall made twice')
        flat = int((np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) < 1e-9).sum())
        if flat:
            say(notes, q, f'{flat} triangles have no area')
    if not leaves:
        return {'ok': False, 'problems': [(0, '', 'nothing was made')], 'notes': [], 'gap': 0}
    every = np.vstack(tris)
    owner = np.repeat(np.arange(len(leaves)), [len(t) for t in tris])
    area = np.linalg.norm(np.cross(every[:, 1] - every[:, 0], every[:, 2] - every[:, 0]), axis=1).sum() / 2
    cell = max(finest, float(np.sqrt(area / 3e6)))
    low, high = every.min((0, 1)), every.max((0, 1))
    pairs = touching(every, owner, low, cell, len(leaves))
    near = [set() for _ in leaves]
    for a, b in pairs:
        near[a].add(b)
        near[b].add(a)
    spot = {id(q): i for i, q in enumerate(leaves)}
    hidden = set()
    for i, (a, b) in enumerate(boxes):
        v = tris[i].reshape(-1, 3)
        some = v[np.linspace(0, len(v) - 1, 24).astype(int)]
        for j, (c, d) in enumerate(boxes):
            if i != j and closed[j] and (np.minimum(b, d) > np.maximum(a, c)).all() and np.prod(np.minimum(b, d) - np.maximum(a, c)) >= .5 * np.prod(b - a):
                much = inside(some, tris[j]).mean()
                if much >= .95:
                    hidden.add(i)
                    say(problems, leaves[i], f'is hidden inside {leaves[j].path()}')
                elif much >= .5:
                    say(notes, leaves[i], f'is about {much:.0%} inside {leaves[j].path()}')
    loose = {id(q) for t in things for p in t.whole() if p.loose for q in p.whole()}
    reach = [i for i, q in enumerate(leaves) if boxes[i][0][2] <= low[2] + cell or id(q) in loose]
    seen = set(reach)
    while reach:
        for j in near[reach.pop()] - seen:
            seen.add(j)
            reach.append(j)
    for i, q in enumerate(leaves):
        if i not in seen and i not in hidden:
            say(problems, q, f'floats: nothing connects it to the ground; its lowest point is {boxes[i][0][2] - low[2]:.0f} mm up')
    joints = 0
    for t in things:
        for p in t.whole():
            for child in p.held:
                name, gap = child.joint
                kids = child.parts if name == 'scatter' else [child]
                for kid in kids:
                    joints += 1
                    mine = {spot[id(q)] for q in kid.solids()}
                    others = {spot[id(q)] for q in p.solids()} - {spot[id(q)] for q in child.solids()}
                    if gap <= cell and not any(near[i] & others for i in mine):
                        say(problems, kid, f'is attached to {p.path()} but does not touch it')
    points = sum(len(q.flat()[0]) for q in leaves)
    return {'ok': not problems, 'problems': problems, 'notes': notes, 'gap': round(2 * cell, 1), 'parts': len(leaves), 'points': points, 'faces': faces, 'triangles': len(every),
            'quads': round(quads / faces, 4), 'joints': joints, 'size': (high - low).round(1).tolist()}


def look(things):
    out = []
    shapes_seen = {}
    for q in [q for t in things for q in t.solids()]:
        v, f = q.flat()[:2]
        v, f = np.asarray(v, float), [tuple(p) for p in f]
        sizes, a, before, face, pair, eid, count = shapes.edges_of(f)
        after = np.empty_like(before)
        after[before] = np.arange(len(a))
        middle = shapes.total(face, v[a], len(f)) / sizes[:, None]
        cross = shapes.total(face, np.cross(v[a] - middle[face], v[a[after]] - middle[face]), len(f)) / 2
        area, normal = np.linalg.norm(cross, axis=1), shapes.unit(cross)
        order = np.argsort(eid, kind='stable')
        first = np.concatenate([[0], np.cumsum(count)[:-1]])
        two = count == 2
        x, y = face[order[first[two]]], face[order[first[two] + 1]]
        real = (area[x] > 1e-9) & (area[y] > 1e-9)
        x, y = x[real], y[real]
        ends = pair[two][real]
        long = np.linalg.norm(v[ends[:, 0]] - v[ends[:, 1]], axis=1)
        bend = np.degrees(np.arccos(np.clip((normal[x] * normal[y]).sum(1), -1, 1)))
        spot = (v[ends[:, 0]] + v[ends[:, 1]]) / 2
        size = float(np.linalg.norm(np.ptp(v, axis=0)))
        row = {'line': q.line, 'name': q.path(), 'size': size}
        hard = bend > 30
        row['sharp'] = float(long[hard].sum())
        row['sharp_at'] = spot[hard][np.argmax(long[hard])].round(1).tolist() if hard.any() else None
        facet = (bend > 4) & (bend <= 30) & (long > size * .02)
        row['facet'] = float(bend[facet].max()) if facet.any() else 0.
        row['facet_at'] = spot[facet][np.argmax(bend[facet])].round(1).tolist() if facet.any() else None
        level = bend < .05
        joined = islands(np.column_stack([x[level], y[level]]).tolist(), len(f)) if level.any() else np.arange(len(f))
        patch = np.bincount(joined, area, len(f))
        top = int(np.argmax(patch))
        row['flat'] = float(patch[top])
        row['flat_part'] = float(patch[top] / max(area.sum(), 1e-12))
        row['flat_at'] = (middle[joined == top] * area[joined == top, None]).sum(0) / max(patch[top], 1e-12)
        row['flat_at'] = row['flat_at'].round(1).tolist()
        row['finest'] = float(np.quantile(long, .05)) if len(long) else 0.
        far = np.sort(np.linalg.norm(v - v.mean(0), axis=1))
        shapes_seen.setdefault((len(v), len(f), *far[np.linspace(0, len(far) - 1, 12).astype(int)].round(3).tolist()), []).append(q.path())
        out.append(row)
    same = sorted((names for names in shapes_seen.values() if len(names) > 1), key=len, reverse=True)
    return out, same


def second_look(things, most=4):
    rows, same = look(things)
    lines = []
    for key, text in (('sharp', '{name} (line {line}) has {sharp:.0f} mm of edges with no rounding at all, the longest at {sharp_at}'),
                      ('flat', '{name} (line {line}) has a perfectly flat patch of {flat:.0f} mm2, {flat_part:.0%} of its surface, around {flat_at}'),
                      ('facet', '{name} (line {line}) shows a visible corner of {facet:.0f} degrees where a curve may be meant, at {facet_at}')):
        for row in sorted(rows, key=lambda r: -r[key])[:most]:
            if row[key] > {'sharp': 1, 'flat': 100, 'facet': 4}[key]:
                lines.append(text.format(**row))
    lines += [f'{len(names)} things are exact copies of one shape: {", ".join(names[:3])}' for names in same[:most]]
    return lines


def borders_count(faces):
    seen = {}
    for q in faces:
        for a, b in zip(q, q[1:] + q[:1]):
            k = (min(a, b), max(a, b))
            seen[k] = seen.get(k, 0) + 1
    return sum(n == 1 for n in seen.values()), sum(n > 2 for n in seen.values())
