import copy
import math
import numpy as np
from . import shapes


class Fail(Exception):
    def __init__(self, text, kind='refused', **facts):
        super().__init__(text)
        self.kind, self.facts, self.trail = kind, facts, []
        self.node = self.file = self.source = None


SIDES = {'top': (0, 0, 1), 'bottom': (0, 0, -1), 'right': (1, 0, 0), 'left': (-1, 0, 0), 'front': (0, 1, 0), 'back': (0, -1, 0)}


class Mark:
    def __init__(self, owner, name, at, facing, up=None):
        self.owner, self.name, self.at, self.facing, self.up = owner, name, np.array(at, float), shapes.unit(facing), None if up is None else shapes.unit(up)


class Thing:
    def __init__(self, name=None, part=None, layout=None):
        self.name, self.part, self.pose, self.layout = name, part, None, layout
        self.parts, self.held, self.marks = [], [], {}
        self.home = self.holder = self.lead = self.joint = None
        self.loose = self.gone = False
        self.line, self.defs, self.error = 0, {}, 0.

    def leaves(self):
        return [self] if self.part is not None else [q for p in self.parts for q in p.leaves()]

    def whole(self):
        return [self] + [q for p in self.parts + self.held for q in p.whole()]

    def solids(self):
        return [q for q in self.whole() if q.part is not None]

    def root(self):
        up = self.holder or self.home
        return up.root() if up else self

    def path(self):
        up = self.holder or self.home
        return f'{up.path()}.{self.name}' if up else self.name or 'unnamed'

    def key(self):
        return f'{self.home.key()}.{self.name}' if self.home and self.name and self.name.replace('.', '').isdigit() else self.name or 'part'

    def flat(self):
        v, f, *more = self.part.mesh() if hasattr(self.part, 'mesh') else self.part
        return [v, f, *more] if self.pose is None else [v @ self.pose[:3, :3].T + self.pose[:3, 3], f, *more]

    def bake(self):
        self.part, self.pose = self.flat(), None

    def box(self):
        points = [q.flat()[0] for q in self.leaves()]
        if not points:
            raise Fail(f'{self.path()} has no mesh')
        return np.min([p.min(0) for p in points], 0), np.max([p.max(0) for p in points], 0)

    def find(self, name):
        for p in self.parts + self.held:
            if p.name == name:
                return p
        if name in self.marks:
            return self.mark(name)
        for p in ([self.lead] if self.lead else []):
            try:
                return p.find(name)
            except Fail:
                pass
        if name in SIDES or name == 'center':
            low, high = (self.lead or self).box()
            way = np.array(SIDES.get(name, (0, 0, 1)), float)
            half = 0 if name == 'center' else way
            return Mark(self, name, (low + high) / 2 + half * (high - low) / 2, way)
        if name in ('start', 'end') and self.layout:
            v, (n, m) = self.flat()[0], self.layout
            c = v[:n * m].reshape(n, m, 3).mean(1)
            return Mark(self, name, c[0], c[0] - c[1]) if name == 'start' else Mark(self, name, c[-1], c[-1] - c[-2])
        known = [p.name for p in self.parts + self.held if p.name] + list(self.marks) + list(SIDES) + ['center']
        raise Fail(f'{self.path()} has nothing called {name}; it has {", ".join(known[:20])}')

    def mark(self, name):
        at, facing, up = self.marks[name]
        return Mark(self, name, at, facing, up)

    def base(self):
        for name in ('base', 'start', 'bottom'):
            try:
                return self.find(name)
            except Fail:
                pass

    def spine(self):
        if self.layout:
            return self
        if self.lead:
            return self.lead.spine()
        if len(self.parts) == 1:
            return self.parts[0].spine()
        raise Fail(f'{self.path()} has no length to follow; use a sweep or tube')

    def rigid(self, pose):
        for q in self.whole():
            if q.part is not None:
                q.pose = pose @ (np.eye(4) if q.pose is None else q.pose)
            for name, (at, facing, up) in q.marks.items():
                q.marks[name] = (pose[:3, :3] @ at + pose[:3, 3], pose[:3, :3] @ facing, None if up is None else pose[:3, :3] @ up)

    def shape(self, change, flip=False):
        for q in self.whole():
            if q.part is not None:
                q.bake()
                v, f, *more = q.part
                q.part = [change(v), [tuple(p)[::-1] for p in f] if flip else f, *more]
            for name, (at, facing, up) in q.marks.items():
                p = change(np.array([at, at + facing] + ([] if up is None else [at + up])))
                q.marks[name] = (p[0], shapes.unit(p[1] - p[0]), None if up is None else shapes.unit(p[2] - p[0]))

    def clone(self):
        twins = {}
        for q in self.whole():
            t = twins[id(q)] = Thing(q.name, copy.deepcopy(q.part) if hasattr(q.part, 'mesh') else None if q.part is None else list(q.part), q.layout)
            t.pose, t.marks, t.loose, t.line, t.error = q.pose, dict(q.marks), q.loose, q.line, q.error
        for q in self.whole():
            t = twins[id(q)]
            t.lead = twins.get(id(q.lead))
            for p in q.parts:
                t.parts.append(twins[id(p)])
                twins[id(p)].home = t
            for p in q.held:
                t.held.append(twins[id(p)])
                twins[id(p)].holder, twins[id(p)].joint = t, p.joint
        out = twins[id(self)]
        out.name = None
        return out

    def leave(self):
        if self.home:
            self.home.parts.remove(self)
        if self.holder:
            self.holder.held.remove(self)
        self.home = self.holder = self.joint = None


def rotation(axis, angle):
    x, y, z = shapes.unit(axis)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def align(a, b):
    c, d = np.cross(a, b), float(a @ b)
    if np.linalg.norm(c) < 1e-12:
        if d > 0:
            return np.eye(3)
        c = np.cross(a, [0, 0, 1] if abs(a[2]) < .9 else [0, 1, 0])
        return rotation(c, math.pi)
    return rotation(c, math.atan2(np.linalg.norm(c), d))


def join(child, target, by, turn, gap):
    r = align(by.facing, -target.facing)
    if by.up is not None and target.up is not None:
        up = r @ by.up
        flat = [shapes.unit(u - target.facing * (u @ target.facing)) for u in (up, target.up)]
        r = rotation(target.facing, math.atan2(np.cross(*flat) @ target.facing, flat[0] @ flat[1])) @ r
    if turn:
        r = rotation(target.facing, math.radians(turn)) @ r
    pose = np.eye(4)
    pose[:3, :3] = r
    pose[:3, 3] = target.at + target.facing * gap - r @ by.at
    child.rigid(pose)
    child.holder, child.joint = target.owner, (target.name, gap)
    target.owner.held.append(child)


def chance(seed, *keys):
    x = 0x9e3779b97f4a7c15
    for k in (seed, *keys):
        x = (x ^ (int(k) & 0xffffffffffffffff)) * 0xbf58476d1ce4e5b9 & 0xffffffffffffffff
        x = (x ^ x >> 27) * 0x94d049bb133111eb & 0xffffffffffffffff
        x ^= x >> 31
    return x / 2 ** 64


def nearest(things, at):
    best = math.inf
    for t in things:
        for q in t.leaves():
            v = q.flat()[0]
            p = v if len(at) == 3 else v[:, [0, 2]]
            best = min(best, float(np.linalg.norm(p - np.array(at, float), axis=1).min()))
    return best
