import ast
import inspect
import math
import operator
import os
from pathlib import Path
import numpy as np
from . import press, shapes
from .claims import Claim
from .faults import DanubeError as DanubeError, close, perhaps
from .reading import foreign, misfit, mistakes, pointed
from .things import Fail, Mark, Thing, chance, join, nearest

FOREIGN = (ValueError, TypeError, KeyError, IndexError, ZeroDivisionError, OverflowError, AttributeError, RecursionError, MemoryError, FloatingPointError)
MISUSED = (ValueError, TypeError, KeyError, IndexError, AttributeError)

PLAIN = (('positional argument', 'unnamed setting'), ('keyword argument', 'named setting'), ('argument', 'setting'), ('keyword', 'name'))


class Mistakes(Fail):
    def __init__(self, found):
        super().__init__(str(found[0]), found[0].kind)
        self.found, self.node = found, found[0].node


class Stop(Exception):
    def __init__(self, kind, value=None):
        self.kind, self.value = kind, value


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
LIMITS = {'steps': 3_000_000, 'points': 12_000_000, 'depth': 60, 'list': 1_000_000, 'things': 20_000}


def translated(e):
    if isinstance(e, shapes.Impossible):
        return Fail(str(e), 'impossible')
    if isinstance(e, ZeroDivisionError):
        return Fail('this divides by zero', 'impossible')
    if isinstance(e, OverflowError):
        return Fail('a number became too large', 'impossible')
    if isinstance(e, (RecursionError, MemoryError)):
        return Fail('this is nested too deeply' if isinstance(e, RecursionError) else 'this needs more memory than there is', 'limit')
    return Fail('this cannot be worked out with these values', 'wrong-value')


def told(x):
    if isinstance(x, str):
        return f'the word "{x[:60]}"'
    if isinstance(x, Def):
        return 'a rule'
    if isinstance(x, Many):
        return f'{len(x.things)} things'
    if isinstance(x, Mark):
        return f'the place {x.name}'
    if isinstance(x, Thing):
        return f'the thing {x.path()}'
    if isinstance(x, np.ndarray):
        return 'a number for every point'
    if isinstance(x, (list, dict)):
        return f'a {"list" if isinstance(x, list) else "table"} of {len(x)}'
    if isinstance(x, tuple):
        return f'({", ".join(map(told, x[:6]))}{", ..." if len(x) > 6 else ""})'
    return str(x)[:60] if x is None or isinstance(x, (bool, int, float)) else 'a Danube word'


def simple(x):
    if isinstance(x, np.ndarray) and x.ndim == 0 or isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        raise Fail('a number became infinite or invalid')
    return x


def is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def wants(op, name, x, kind):
    ok = {'number': is_number(x), 'size': is_number(x) and x > 0, 'point': isinstance(x, tuple) and len(x) in (2, 3) and all(map(is_number, x)),
          'point3': isinstance(x, tuple) and len(x) == 3 and all(map(is_number, x)),
          'spread': is_number(x) and x > 0 or isinstance(x, tuple) and len(x) in (2, 3) and all(is_number(k) and k > 0 for k in x),
          'whole': isinstance(x, int) and not isinstance(x, bool) and x >= 1, 'yes': isinstance(x, bool), 'word': isinstance(x, str),
          'points2': isinstance(x, list) and len(x) >= 2 and all(isinstance(p, tuple) and len(p) == 2 and all(map(is_number, p)) for p in x),
          'points3': isinstance(x, list) and len(x) >= 2 and all(isinstance(p, tuple) and len(p) == 3 and all(map(is_number, p)) for p in x)}
    if not ok[kind]:
        words = {'size': 'a number above zero', 'point': 'a point such as (10, 20) or (10, 20, 30)', 'point3': 'three numbers', 'spread': 'a size above zero',
                 'whole': 'a whole number of 1 or more', 'yes': 'True or False', 'word': 'a word in quotes', 'points2': 'a list of (a, b) points',
                 'points3': 'a list of (x, y, z) points', 'number': 'a number'}
        raise Fail(f'{op}: {name} must be {words[kind]}, not {told(x)}', 'wrong-value', setting=name, wanted=words[kind], got=told(x))
    return x


def stated(op, **values):
    missing = [f'{name}=' for name, value in values.items() if value is None]
    if missing:
        raise Fail(f'{op} needs {", ".join(missing)}; Danube does not choose a value for you', 'missing-setting', setting=missing[0][:-1])


class Def:
    def __init__(self, name, args, body, scope, single, origin):
        self.name, self.body, self.scope, self.single, self.origin = name, body, scope, single, origin
        if args.vararg or args.kwarg or args.kwonlyargs or args.posonlyargs:
            raise Fail('settings must be plain names')
        self.names = [a.arg for a in args.args]
        self.defaults = args.defaults


class Many:
    def __init__(self, things):
        self.things = things


READING = {'box', 'volume', 'points', 'faces', 'item', 'items'}


class Run:
    def __init__(self, folder, limits=None, detail=1):
        self.folder, self.limits, self.trail, self.detail, self.notes = folder, {**LIMITS, **(limits or {})}, (), detail, []
        self.steps = self.depth = self.points = self.count = 0
        self.origin = (None, None)
        self.frames, self.line, self.claims, self.listed, self.known, self.asking = [[]], 0, [], 0., {}, False
        self.words = {n[5:]: getattr(self, n) for n in dir(self) if n.startswith('make_')}
        self.verbs = {n[3:]: getattr(self, n) for n in dir(self) if n.startswith('do_')}
        self.words.update({k: self.lift(f) for k, f in {'sin': np.sin, 'cos': np.cos, 'tan': np.tan, 'exp': np.exp, 'log': np.log, 'sqrt': np.sqrt, 'atan2': np.arctan2,
                                                      'asin': np.arcsin, 'acos': np.arccos, 'floor': np.floor, 'ceil': np.ceil, 'sinh': np.sinh, 'cosh': np.cosh, 'tanh': np.tanh, 'sign': np.sign, 'radians': np.radians,
                                                      'degrees': np.degrees, 'abs': np.abs, 'where': np.where}.items()})
        self.words.update(hypot=self.far, min=self.least, max=self.most, round=lambda x, n=0: round(x, n), len=len, sum=sum, sorted=sorted, int=int, float=float, reversed=lambda x: list(x)[::-1],
                          range=self.range, zip=lambda *a: [tuple(p) for p in zip(*a)], enumerate=lambda a: [tuple(p) for p in enumerate(a)], list=list, tuple=tuple)

    def lift(self, f):
        many = getattr(f, 'nin', 3)

        def lifted(*a):
            if len(a) != many:
                raise Fail(f'this needs {many} value{"s" if many > 1 else ""}, not {len(a)}', 'too-many-settings' if len(a) > many else 'missing-setting')
            return f(*a) if any(isinstance(x, np.ndarray) for x in a) else simple(f(*a))
        return lifted

    def far(self, *a):
        if len(a) < 2:
            raise Fail('hypot needs 2 or more values', 'missing-setting')
        return self.fold(self.lift(np.hypot), a)

    def least(self, *a):
        a = a[0] if len(a) == 1 else a
        return self.fold(np.minimum, a) if any(isinstance(x, np.ndarray) for x in a) else min(a)

    def most(self, *a):
        a = a[0] if len(a) == 1 else a
        return self.fold(np.maximum, a) if any(isinstance(x, np.ndarray) for x in a) else max(a)

    def fold(self, f, a):
        out = a[0]
        for x in a[1:]:
            out = f(out, x)
        return out

    def range(self, *a):
        r = range(*a)
        if len(r) > self.limits['list']:
            raise Fail('the range is too long', 'limit')
        return list(r)

    def asked(self, question):
        kept, high, sizes = (self.steps, self.points, self.count, self.listed, self.line, self.depth, self.origin), len(self.frames), (len(self.notes), len(self.claims))
        self.asking = True
        try:
            return question()
        except (Fail, *FOREIGN):
            return math.inf
        finally:
            self.asking = False
            self.steps, self.points, self.count, self.listed, self.line, self.depth, self.origin = kept
            del self.frames[high:], self.notes[sizes[0]:], self.claims[sizes[1]:]

    def settled(self):
        if self.asking:
            raise Fail('a formula may not change anything while it is being measured')

    def tick(self, node, cost=1):
        self.steps += cost
        self.line = getattr(node, 'lineno', self.line)
        if self.steps > self.limits['steps']:
            raise Fail('the program runs too long; it may never finish', 'limit')

    def room(self, n):
        if self.points + n > self.limits['points']:
            raise Fail(f'this would make about {int(self.points + n):,} points; the limit is {self.limits["points"]:,}. Use a larger step', 'limit')

    def value(self, node, scope):
        try:
            self.tick(node)
            kind = type(node)
            if kind is ast.Constant:
                if isinstance(node.value, (int, float, str, bool, type(None))):
                    return node.value
                raise Fail('that kind of value is not allowed')
            if kind is ast.Name:
                if node.id in scope:
                    return scope[node.id]
                if node.id == 'pi':
                    return math.pi
                if node.id in self.words:
                    return self.words[node.id]
                near = close(node.id, [*scope.names(), *self.words])
                raise Fail(f'{node.id} is not known here{perhaps(near)}', 'unknown-name', got=node.id, near=near)
            if kind is ast.List:
                return self.several(node.elts, scope)
            if kind is ast.Tuple:
                return tuple(self.several(node.elts, scope))
            if kind is ast.Dict:
                return self.table(node, scope)
            if kind is ast.UnaryOp:
                x = self.value(node.operand, scope)
                if isinstance(node.op, ast.Not):
                    return not self.true(x)
                if not isinstance(x, (int, float, np.ndarray)):
                    raise Fail(f'arithmetic needs numbers, not {told(x)}', 'wrong-value', wanted='a number', got=told(x))
                return -x if isinstance(node.op, ast.USub) else +x
            if kind is ast.BinOp:
                return self.binary(node, self.value(node.left, scope), self.value(node.right, scope))
            if kind is ast.Compare:
                left, out = self.value(node.left, scope), True
                for op, right in zip(node.ops, node.comparators):
                    right = self.value(right, scope)
                    if type(op) not in COMPARE:
                        raise Fail('use < <= > >= == != to compare')
                    try:
                        now = COMPARE[type(op)](left, right)
                    except TypeError:
                        raise Fail(f'{told(left)} and {told(right)} have no order', 'wrong-value') from None
                    out = out & now if isinstance(now, np.ndarray) or isinstance(out, np.ndarray) else bool(out and now)
                    left = right
                return out
            if kind is ast.BoolOp:
                for n in node.values:
                    x = self.value(n, scope)
                    if self.true(x) != isinstance(node.op, ast.And):
                        return x
                return x
            if kind is ast.IfExp:
                return self.value(node.body if self.true(self.value(node.test, scope)) else node.orelse, scope)
            if kind is ast.Lambda:
                return Def('lambda', node.args, node.body, scope, True, self.origin)
            if kind in (ast.ListComp, ast.GeneratorExp):
                return self.comprehend(node, scope)
            if kind is ast.Subscript:
                return self.pick(node, scope)
            if kind is ast.Attribute:
                owner = self.value(node.value, scope)
                if isinstance(owner, Mark) and node.attr in ('at', 'facing'):
                    return tuple(getattr(owner, node.attr).tolist())
                shared = owner if isinstance(owner, dict) else owner.defs if isinstance(owner, Thing) else {}
                if plain(shared.get(node.attr)):
                    return shared[node.attr]
                if isinstance(owner, Thing):
                    return self.alive(owner).find(node.attr)
                raise Fail(f'.{node.attr} is not allowed here')
            if kind is ast.Call:
                return self.call(node, scope)
            raise foreign(node)
        except Fail as e:
            self.place(e, node)
            raise
        except FOREIGN as e:
            raise self.place(translated(e), node) from e

    def several(self, nodes, scope):
        out = []
        for n in nodes:
            if isinstance(n, ast.Starred):
                out.extend(self.items(self.value(n.value, scope)))
                if len(out) > self.limits['list']:
                    raise Fail('the list is too long', 'limit')
            else:
                out.append(self.value(n, scope))
        return out

    def table(self, node, scope):
        out = {}
        for key, item in zip(node.keys, node.values):
            if key is None:
                raise Fail('** is not part of Danube')
            name = self.value(key, scope)
            if not isinstance(name, str) and not is_number(name):
                raise Fail('a table is looked up by words or numbers')
            if name in out:
                raise Fail(f'the table has {name} twice')
            out[name] = self.value(item, scope)
        return out

    def true(self, x):
        if isinstance(x, np.ndarray):
            raise Fail('use where(test, a, b) for a choice at every point')
        return bool(x)

    def binary(self, node, a, b):
        op = type(node.op)
        lists = isinstance(a, (list, tuple)), isinstance(b, (list, tuple))
        if any(lists):
            if op is ast.Add and type(a) is type(b) and len(a) + len(b) <= self.limits['list']:
                self.tick(node, len(a) // 100 + len(b) // 100)
                return a + b
            raise Fail('lists can only be joined with + to the same kind')
        odd = [x for x in (a, b) if not isinstance(x, (int, float, np.ndarray))]
        if odd:
            raise Fail(f'arithmetic needs numbers, not {told(odd[0])}', 'wrong-value', wanted='a number', got=told(odd[0]))
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            self.tick(node, max(np.size(a), np.size(b)) // 10000)
            a, b = (float(x) if isinstance(x, int) else x for x in (a, b))
        if op is ast.Pow:
            if isinstance(a, int) and isinstance(b, int) and (abs(b) > 64 or abs(a) > 1e6):
                a = float(a)
            out = a ** b
            if isinstance(out, complex):
                raise Fail('that power has no real answer')
            return simple(out)
        if op not in BINARY:
            raise Fail('that operator is not part of Danube')
        out = simple(BINARY[op](a, b))
        if isinstance(out, int) and abs(out) > 2 ** 200:
            raise Fail('a number became too large')
        return out

    def comprehend(self, node, scope):
        out = []

        def walk(k, inner):
            if k == len(node.generators):
                out.append(self.value(node.elt, inner))
                return
            g = node.generators[k]
            for x in self.items(self.value(g.iter, inner)):
                self.tick(node)
                now = Scope(inner)
                self.assign(g.target, x, now, False)
                if all(self.true(self.value(t, now)) for t in g.ifs):
                    walk(k + 1, now)
        walk(0, scope)
        return out

    def items(self, x):
        if isinstance(x, (list, tuple, dict)):
            return list(x)
        if isinstance(x, Many):
            return list(x.things)
        if isinstance(x, Thing):
            return list(x.parts)
        raise Fail('a loop needs a list, a range or a group')

    def pick(self, node, scope):
        x = self.value(node.value, scope)
        if isinstance(node.slice, ast.Slice):
            if node.slice.step:
                raise Fail('steps in a slice are not part of Danube')
            spot = slice(*(None if n is None else self.value(n, scope) for n in (node.slice.lower, node.slice.upper)))
        else:
            spot = self.value(node.slice, scope)
        if isinstance(x, Thing):
            parts = self.alive(x).parts
            if isinstance(spot, tuple):
                name = '.'.join(str(n + 1) for n in spot)
                for p in parts:
                    if p.name == name:
                        return p
                raise Fail(f'{x.path()} has no part at {spot}')
            if isinstance(spot, slice):
                chosen = parts[spot]
                if not chosen or spot.stop is not None and spot.stop > len(parts):
                    raise Fail(f'{x.path()} has {len(parts)} parts')
                return Many(chosen)
            if not isinstance(spot, int) or not -len(parts) <= spot < len(parts):
                raise Fail(f'{x.path()} has {len(parts)} parts, counted from 0 in [ ] or from 1 in item( )')
            return parts[spot]
        if isinstance(x, Many):
            x = x.things
        if isinstance(x, dict):
            if not isinstance(spot, str) and not is_number(spot) or spot not in x:
                raise Fail(f'the table has no {str(spot)[:40]}; it has {", ".join(map(str, list(x)[:12]))}')
            return x[spot]
        if not isinstance(x, (list, tuple)):
            raise Fail('[ ] needs a list, a table or a thing with parts')
        if isinstance(spot, slice):
            if not all(n is None or isinstance(n, int) for n in (spot.start, spot.stop)):
                raise Fail('a slice needs whole numbers', 'wrong-value')
        elif not isinstance(spot, int):
            raise Fail(f'a list is counted with whole numbers, not {told(spot)}', 'wrong-value', wanted='a whole number', got=told(spot))
        elif not -len(x) <= spot < len(x):
            raise Fail(f'the list has {len(x)} values, counted from 0, so there is no [{spot}]', 'out-of-range', got=str(spot))
        return x[spot]

    def alive(self, t):
        for q in ([t] if isinstance(t, Thing) else t.things):
            if q.gone:
                raise Fail(f'{q.name or "that thing"} was removed or used up earlier')
        return t

    def call(self, node, scope):
        args = self.several(node.args, scope)
        named = {}
        for k in node.keywords:
            if k.arg is None:
                raise Fail('** is not part of Danube')
            named[k.arg] = self.value(k.value, scope)
        self.tick(node)
        if isinstance(node.func, ast.Attribute):
            owner, name = self.value(node.func.value, scope), node.func.attr
            if isinstance(owner, list) and name == 'append' and len(args) == 1 and not named:
                self.settled()
                if len(owner) >= self.limits['list']:
                    raise Fail('the list is too long', 'limit')
                return owner.append(args[0])
            if isinstance(owner, dict):
                if name not in owner:
                    raise Fail(f'the file has no {name}')
                return self.use_def(owner[name], args, named, node)
            if not isinstance(owner, (Thing, Many)):
                raise Fail(f'.{name}( ) needs a thing')
            self.alive(owner)
            things = owner.things if isinstance(owner, Many) else [owner]
            if isinstance(owner, Thing) and name in owner.defs:
                return self.use_def(owner.defs[name], args, named, node)
            if name not in self.verbs:
                near = close(name, [*self.verbs, *getattr(owner, 'defs', {})])
                raise Fail(f'{name} is not a word{perhaps(near) or "; the words are " + ", ".join(sorted(self.verbs))}', 'unknown-word', got=name, near=near)
            if name not in READING:
                self.settled()
            return self.fit(name, self.verbs[name], args, named, (owner, things))
        return self.use_def(self.value(node.func, scope), args, named, node)

    def use_def(self, f, args, named, node):
        if not isinstance(f, Def):
            if not callable(f):
                raise Fail('that is not something you can call')
            return simple(self.fit(getattr(getattr(node, 'func', None), 'id', 'that'), f, args, named))
        late = dict(zip(f.names[len(f.names) - len(f.defaults):], f.defaults))
        wrong = misfit(f.name, (f.names, set(f.names) - set(late), False, False), len(args), named)
        if wrong:
            raise wrong
        given = {**dict(zip(f.names, args)), **named}
        scope = Scope(f.scope)
        self.depth += 1
        if self.depth > self.limits['depth']:
            raise Fail(f'{f.name} calls itself too many times', 'limit')
        called, caller = getattr(node, 'lineno', 0), self.origin
        self.origin = f.origin
        try:
            for n in f.names:
                scope.own[n] = given[n] if n in given else self.value(late[n], f.scope)
            if f.single:
                return self.value(f.body, scope)
            self.frames.append([])
            out = None
            try:
                self.body(f.body, scope)
            except Stop as s:
                if s.kind != 'return':
                    raise
                out = s.value
            return self.wrap(out, self.frames.pop())
        except Fail as e:
            if e.source is None:
                e.source, e.file = self.origin
            e.trail.append((f.name, called, caller[1]))
            self.line = called
            raise
        finally:
            self.depth -= 1
            self.origin = caller

    def wrap(self, out, made):
        mine = [t for t in made if not t.gone and t.home is None and t.holder is None]
        if isinstance(out, Thing) and out in mine or out is None and mine:
            box = Thing()
            box.line, box.lead = self.line, out
            for t in mine:
                t.home = box
                box.parts.append(t)
            self.tidy(box)
            self.frames[-1].append(box)
            return box
        self.frames[-1].extend(mine)
        return out

    def tidy(self, box):
        seen = {}
        for t in box.parts + box.held:
            t.name = t.name or 'part'
            seen[t.name] = seen.get(t.name, 0) + 1
            if seen[t.name] > 1:
                t.name = f'{t.name}~{seen[t.name]}'

    def takes(self, name, f):
        if name not in self.known:
            try:
                every = list(inspect.signature(f).parameters.values())[2 if f == self.verbs.get(name) else 0:]
            except ValueError:
                self.known[name] = None
                return None
            plain_ones = [p for p in every if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            kinds = {p.kind for p in every}
            self.known[name] = [p.name for p in plain_ones], {p.name for p in plain_ones if p.default is p.empty}, inspect.Parameter.VAR_POSITIONAL in kinds, inspect.Parameter.VAR_KEYWORD in kinds
        return self.known[name]

    def place(self, fail, node):
        if fail.node is None:
            func = getattr(node, 'func', None)
            name, known = (func.attr, self.verbs) if isinstance(func, ast.Attribute) else (getattr(func, 'id', None), self.words)
            fail.node = pointed(node, fail, self.takes(name, known[name]) if name in known else None)
        return fail

    def read(self, text):
        body = parse(text)
        found = mistakes(body, self.words, self.verbs, self.takes)
        if found:
            raise Mistakes(found)
        return body

    def fit(self, name, f, args, named, before=()):
        takes = self.takes(name, f) if f in (self.words.get(name), self.verbs.get(name)) else None
        wrong = takes and misfit(name, takes, len(args), named)
        if wrong:
            raise wrong
        try:
            return f(*before, *args, **named)
        except shapes.Impossible:
            raise
        except MISUSED as e:
            raise Fail(f'{name} cannot use {", ".join(map(told, [*args, *named.values()])) or "nothing"}', 'wrong-value') from e

    def assign(self, target, x, scope, named=True):
        if isinstance(target, ast.Name):
            if target.id in self.words or target.id == 'pi':
                raise Fail(f'{target.id} is already a Danube word; pick another name')
            if named and isinstance(x, Thing) and x.name is None:
                x.name = target.id
            scope.own[target.id] = x
        elif isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(x, (list, tuple)) or len(x) != len(target.elts):
                raise Fail(f'{len(target.elts)} names cannot be set from {told(x)}', 'wrong-value', wanted=f'{len(target.elts)} values', got=told(x))
            for t, y in zip(target.elts, x):
                self.assign(t, y, scope, named)
        else:
            raise Fail('only a plain name can be set')

    def body(self, nodes, scope):
        try:
            for node in nodes:
                self.tick(node)
                kind = type(node)
                if kind is ast.Assign:
                    x = self.value(node.value, scope)
                    for t in node.targets:
                        self.assign(t, x, scope)
                elif kind is ast.AugAssign:
                    self.assign(node.target, self.binary(node, self.value(node.target, scope), self.value(node.value, scope)), scope)
                elif kind is ast.Expr:
                    x = self.value(node.value, scope)
                    if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'use':
                        self.spill(x, scope)
                elif kind is ast.For and not node.orelse:
                    for x in self.items(self.value(node.iter, scope)):
                        self.assign(node.target, x, scope, False)
                        if self.loop(node.body, scope):
                            break
                elif kind is ast.While and not node.orelse:
                    while self.true(self.value(node.test, scope)):
                        if self.loop(node.body, scope):
                            break
                elif kind is ast.If:
                    self.body(node.body if self.true(self.value(node.test, scope)) else node.orelse, scope)
                elif kind is ast.FunctionDef and not node.decorator_list:
                    if node.name in self.words or node.name in self.verbs:
                        raise Fail(f'{node.name} is already a Danube word; pick another name')
                    scope.own[node.name] = Def(node.name, node.args, node.body, scope, False, self.origin)
                elif kind is ast.Return:
                    raise Stop('return', None if node.value is None else self.value(node.value, scope))
                elif kind in (ast.Break, ast.Continue):
                    raise Stop('break' if kind is ast.Break else 'continue')
                elif kind is not ast.Pass:
                    raise foreign(node)
        except Fail as e:
            self.place(e, node)
            raise
        except FOREIGN as e:
            raise self.place(translated(e), node) from e

    def loop(self, nodes, scope):
        try:
            self.body(nodes, scope)
        except Stop as s:
            if s.kind == 'return':
                raise
            return s.kind == 'break'

    def spill(self, box, scope):
        if isinstance(box, dict):
            return scope.own.update(box)
        box.gone = True
        for t in list(box.parts):
            t.home = None
            self.frames[-1].append(t)
            scope.own[t.name] = t
        for k, d in box.defs.items():
            scope.own[k] = d

    def born(self, t, error=None):
        self.settled()
        if error is not None:
            t.error = error + self.listed
        t.line = t.line or self.line
        self.count += 1
        if self.count > self.limits['things']:
            raise Fail('too many separate things', 'limit')
        for q in t.leaves():
            self.sound(q)
            self.points += len(q.flat()[0])
        self.room(0)
        self.frames[-1].append(t)
        return t

    def sound(self, q):
        v = q.flat()[0]
        if not len(v) or not len(q.flat()[1]):
            raise Fail('that makes an empty mesh')
        if not np.isfinite(v).all() or np.abs(v).max() > 1e7:
            raise Fail('that makes points that are invalid or absurdly far away')

    def fine(self, op, error, step):
        error = .1 if error is None else wants(op, 'error', error, 'size')
        step = math.inf if step is None else wants(op, 'step', step, 'size')
        return error / self.detail, step / self.detail

    def make_sweep(self, path, outline=None, radius=None, error=None, step=None, ring=False, scale=None, twist=0, smooth=True, closed=True):
        wants('sweep', 'path', path, 'points3'), wants('sweep', 'twist', twist, 'number')
        for name, x in (('ring', ring), ('smooth', smooth), ('closed', closed)):
            wants('sweep', name, x, 'yes')
        error, step = self.fine('sweep', error, step)
        if (outline is None) == (radius is None):
            raise Fail('sweep needs either a radius or an outline')
        if outline is None:
            outline = self.round(wants('sweep', 'radius', radius, 'size'), error, step)
        wants('sweep', 'outline', outline, 'points2')
        if closed and len(outline) < 3 or ring and len(path) < 3:
            raise Fail('sweep needs 3 or more points for a closed outline or a ring')
        if any(p == q for pts in (path, outline) for p, q in zip(pts, pts[1:])):
            raise Fail('sweep has the same point twice in a row')
        rule, grown = self.point_rule(scale), [1.]

        def sized(t):
            much = rule(t)
            grown.append(float(np.max(np.abs(much))))
            return much
        v, f, layout = shapes.sweep(path, outline, error, step, lambda n: self.room(n * len(outline)), ring, sized if rule else None, twist, smooth, closed)
        n, m = layout
        reach, most = max(math.hypot(*p) for p in outline), max(grown)
        if smooth and len(path) > 2:
            off = shapes.sag(v[:n * m].reshape(n, m, 3), ring)
        else:
            off = (error if rule else 0) + (shapes.flatness(reach * most, 360 / min(360, abs(twist) / max(1, n - 1))) if twist else 0)
        off += shapes.skew(v[:n * m].reshape(n, m, 3), ring, closed)
        flat = 0 if radius is None else shapes.flatness(radius, m) if closed else 2 * radius * math.sin(math.pi / m)
        return self.born(Thing(None, [v, f], layout), off + flat * most + self.listed * (most - 1))

    def round(self, radius, error, step=math.inf):
        return self.ring(radius, 4 * math.ceil(max(6, math.pi / math.acos(max(0, 1 - error / radius)), min(1e7, 2 * math.pi * radius / step)) / 4))

    def make_lathe(self, profile, sides=None, error=None, step=None):
        wants('lathe', 'profile', profile, 'points2')
        error, step = self.fine('lathe', error, step)
        reach = max(abs(p[0]) for p in profile)
        if reach == 0 or min(p[0] for p in profile) < 0:
            raise Fail('lathe: each profile point is (distance from the middle, height), and distances cannot be below 0')
        exact = sides is not None
        sides = wants('lathe', 'sides', sides, 'whole') if exact else len(self.round(reach, error, step))
        if sides < 3:
            raise Fail('lathe needs 3 or more sides')
        self.room(len(profile) * sides)
        off = 0 if exact else shapes.flatness(reach, sides)
        return self.born(Thing(None, list(shapes.lathe(profile, sides))), off)

    def make_surface(self, form, u=(0, 1), v=(0, 1), error=None, step=None, ring=False, thickness=0):
        error, step = self.fine('surface', error, step)
        wants('surface', 'ring', ring, 'yes'), wants('surface', 'thickness', thickness, 'number')
        if isinstance(form, Def):
            for name, x in (('u', u), ('v', v)):
                if len(wants('surface', name, x, 'point')) != 2 or x[0] >= x[1]:
                    raise Fail(f'surface: {name} must go from low to high')
            f = self.point_rule(form)

            def rule(us, vs):
                a, b = np.meshgrid(us, vs, indexing='ij')
                return self.spread(f(a.ravel(), b.ravel()), a.size).reshape(*a.shape, 3)
            us, vs = np.linspace(*map(float, u), 9), np.linspace(*map(float, v), 9)
        else:
            if not isinstance(form, list) or len(form) < (3 if ring else 2):
                raise Fail('surface needs a formula, or a list of 2 or more curves (3 with ring=True)')
            for c in form:
                wants('surface', 'each curve', c, 'points3')
            rule, us, vs = shapes.through(form, ring)
        v, f, layout = shapes.surface(rule, us, vs, error, step, self.room, thickness)
        return self.born(Thing(None, [v, f], layout), shapes.layers(v, f, error) if thickness else error)

    def spread(self, out, n):
        if not isinstance(out, tuple) or len(out) != 3 or not all(isinstance(k, (int, float, np.ndarray)) for k in out):
            raise Fail('the formula must give back (x, y, z)')
        return np.column_stack([np.broadcast_to(np.asarray(k, float), (n,)) for k in out])

    def make_mesh(self, points, faces, kind='f64', **more):
        if kind not in ('f64', 'f32'):
            raise Fail("mesh: kind is 'f64' or 'f32'")
        if isinstance(points, str):
            points = [tuple(map(float, p.split(','))) for p in points.split()]
        if isinstance(faces, str):
            faces = [tuple(map(int, q.split(','))) for q in faces.split()]
        wants('mesh', 'points', points, 'points3')
        faces = [tuple(q) for q in faces]
        n = len(points)
        self.room(n)
        if not faces or any(len(q) < 3 or len(set(q)) < len(q) or not all(isinstance(i, int) and 0 <= i < n for i in q) for q in faces):
            raise Fail('mesh: every face needs 3 or more different points that exist')
        fields = {}
        for k, x in more.items():
            x = [tuple(map(float, p.split(','))) for p in x.split()] if isinstance(x, str) else x
            if not isinstance(x, list) or len(x) != n or not all(isinstance(p, tuple) and len(p) == len(x[0]) and all(map(is_number, p)) for p in x):
                raise Fail(f'mesh: {k} needs one group of numbers for every point')
            fields[k] = np.array(x, float)
        return self.born(Thing(None, [np.array(points, np.float32 if kind == 'f32' else float), faces, *([fields] if fields else [])]), 0)

    def make_solid(self, inside, low, high, cell, error=None):
        wants('solid', 'low', low, 'point3'), wants('solid', 'high', high, 'point3')
        cell, (error, _) = wants('solid', 'cell', cell, 'size'), self.fine('solid', error, None)
        if any(a >= b for a, b in zip(low, high)):
            raise Fail('solid: low must be below high')
        much = math.prod((b - a) / cell + 1 for a, b in zip(low, high))
        if much > 6e7:
            raise Fail('solid: the cells are too small for that box')
        self.tick(None, int(much / 1e4))
        v, f, miss = shapes.solid(self.point_rule(inside), low, high, cell, error, self.room)
        if miss > error * 2:
            self.notes.append((self.line, 'solid', f'is up to {miss:.2g} mm away from its formula; use a smaller cell'))
        return self.born(Thing(None, [v, f]), max(error, miss))

    def point_rule(self, f):
        if f is None:
            return None
        if not isinstance(f, Def):
            raise Fail('that setting needs a rule such as lambda t: 1 - t')
        node = ast.Constant(0)
        node.lineno = self.line
        return lambda *a: self.use_def(f, list(a), {}, node)

    def make_group(self, *things, **named):
        self.settled()
        box = Thing()
        for name, t in [(None, t) for t in things] + list(named.items()):
            for q in (t.things if isinstance(t, Many) else t if isinstance(t, list) else [t]):
                if not isinstance(q, Thing):
                    raise Fail('group needs things')
                self.alive(q)
                if q.home or q.holder:
                    raise Fail(f'{q.path()} already belongs to something')
                if q in box.parts:
                    raise Fail(f'{q.name} is listed twice')
                q.name = name or q.name
                box.parts.append(q)
        if not box.parts:
            raise Fail('group needs things')
        for q in box.parts:
            q.home = box
        self.tidy(box)
        box.line = self.line
        self.frames[-1].append(box)
        return box

    def make_claim(self, thing, relation, other=None, **limits):
        self.settled()
        self.claims.append(Claim(self.line, thing, relation, other, limits))
        if len(self.claims) > self.limits['things']:
            raise Fail('too many claims', 'limit')

    def make_use(self, file):
        self.settled()
        wants('use', 'file', file, 'word')
        path = os.path.realpath(os.path.join(self.folder, file))
        found = next((p for p in (path, path + '.danube') if os.path.isfile(p)), None)
        if found is None or os.path.commonpath([found, os.path.realpath(self.folder)]) != os.path.realpath(self.folder):
            raise Fail(f'there is no file {file} in this folder')
        if found in self.trail or len(self.trail) > 20:
            raise Fail(f'{file} uses itself')
        text = Path(found).read_text(encoding='utf-8')
        scope, line, kept, caller = Scope(), self.line, self.trail, self.origin
        self.trail, self.origin = (*self.trail, found), (text, os.path.relpath(found, os.path.realpath(self.folder)))
        self.frames.append([])
        try:
            self.body(self.read(text), scope)
        except Fail as e:
            if e.source is None:
                e.source, e.file = self.origin
            e.trail.append((file, line, caller[1]))
            self.line = line
            raise
        self.line, self.trail, self.origin = line, kept, caller
        box = self.wrap(None, self.frames.pop())
        defs = {k: v for k, v in scope.own.items() if isinstance(v, Def) or plain(v)}
        if box is None:
            if not defs:
                raise Fail(f'{file} makes nothing')
            return defs
        box.defs = defs
        return box

    def make_circle(self, radius, sides=None, error=None):
        wants('circle', 'radius', radius, 'size')
        if sides is None:
            out = self.round(radius, self.fine('circle', error, None)[0])
            self.listed = max(self.listed, shapes.flatness(radius, len(out)))
            return out
        if wants('circle', 'sides', sides, 'whole') < 3:
            raise Fail('circle needs 3 or more sides')
        return self.ring(radius, sides)

    def ring(self, radius, sides):
        self.room(sides)
        return [(radius * math.cos(2 * math.pi * k / sides), radius * math.sin(2 * math.pi * k / sides)) for k in range(sides)]

    def make_curve(self, form, low=0, high=1, error=None, step=None, closed=False):
        error, step = self.fine('curve', error, step)
        self.listed = max(self.listed, error)
        if isinstance(form, Def):
            if not wants('curve', 'low', low, 'number') < wants('curve', 'high', high, 'number'):
                raise Fail('curve: low must be below high')
            f = self.point_rule(form)

            def rule(t):
                out = f(t)
                if not isinstance(out, tuple) or len(out) not in (2, 3):
                    raise Fail('the formula must give back (x, y) or (x, y, z)')
                return np.column_stack([np.broadcast_to(np.asarray(k, float), t.shape) for k in out])
            out = rule(shapes.follow(rule, np.linspace(low, high, 9), error, step, self.room))
            if np.linalg.norm(out[0] - out[-1]) < 1e-9 * np.abs(out).max():
                out = out[:-1]
        else:
            wants('curve', 'points', form, 'points3' if isinstance(form, list) and form and isinstance(form[0], tuple) and len(form[0]) == 3 else 'points2')
            out = shapes.curve(form, error, step, self.room, closed)
        return [tuple(p) for p in out.tolist()]

    def make_dot(self, a, b):
        return simple(sum(x * y for x, y in zip(a, b, strict=True)))

    def make_cross(self, a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    def make_add(self, *a):
        return tuple(sum(k) for k in zip(*a, strict=True))

    def make_times(self, a, k):
        return tuple(x * k for x in a)

    def make_length(self, a):
        return self.words['sqrt'](sum(x * x for x in a))

    def make_unit(self, a):
        size = self.make_length(a)
        return tuple(x / size for x in a)

    def make_slope(self, rule, at, by=1e-5):
        f, h = self.point_rule(rule), by * max(1, abs(wants('slope', 'at', at, 'number')))
        a, b = f(at - h), f(at + h)
        return tuple(simple((y - x) / (2 * h)) for x, y in zip(a, b)) if isinstance(a, tuple) else simple((b - a) / (2 * h))

    def make_solve(self, rule, low, high):
        f = self.point_rule(rule)
        a, b = f(low), f(high)
        if a * b > 0:
            raise Fail('solve: the rule must be below zero at one end and above zero at the other')
        for _ in range(100):
            mid = (low + high) / 2
            c = f(mid)
            low, a, high = (mid, c, high) if a * c > 0 else (low, a, mid)
        return (low + high) / 2

    def make_area(self, rule, low, high):
        x, w = np.polynomial.legendre.leggauss(16)
        ends = np.linspace(low, high, 65)
        half = np.diff(ends)[:, None] / 2
        spots = (ends[:-1, None] + half * (x + 1)).ravel()
        out = np.broadcast_to(np.asarray(self.point_rule(rule)(spots), float), spots.shape)
        return simple((out * (half * w).ravel()).sum())

    def make_vary(self, low, high, *seed):
        if not seed:
            raise Fail('vary needs a seed number, so the result is always the same')
        return low + (high - low) * chance(*(int(round(s * 1000)) for s in seed))

    def make_mix(self, a, b, t):
        return a + (b - a) * t

    def make_clamp(self, x, low, high):
        return self.least(self.most(x, low), high)

    def make_noise(self, x, y, z, size=1):
        flat = np.broadcast_arrays(*(np.asarray(k, float) for k in (x, y, z)))
        out = shapes.rough(np.column_stack([k.ravel() for k in flat]), wants('noise', 'size', size, 'size'))
        return simple(out[0]) if flat[0].ndim == 0 else out

    def make_scatter(self, thing, along=None, over=None, count=None, start=0.0, end=1.0, turn=None, angle=None, size=1, sink=None, seed=None, spacing=0, toward=None, within=None, wobble=0):
        self.settled()
        wants('scatter', 'count', count, 'whole')
        if (along is None) == (over is None):
            raise Fail('scatter needs either along= or over=')
        chosen = over is not None or bool(wobble) or isinstance(size, tuple)
        stated('scatter', sink=sink, **({'turn': turn, 'angle': angle} if along is not None else {}), **({'seed': seed} if chosen else {}), **({'within': within} if toward is not None else {}))
        host = along if along is not None else over
        if not isinstance(host, Thing):
            raise Fail('scatter goes along or over a thing')
        self.alive(host)
        if isinstance(thing, Thing):
            self.alive(thing)
            if thing.home or thing.holder:
                raise Fail('scatter needs a thing that is not part of something else')
        elif not isinstance(thing, Def):
            raise Fail('scatter needs a thing, or a rule such as lambda i: leaf(size=i)')
        marks = self.along(host.spine(), count, start, end, turn, angle, wobble, seed) if along is not None else self.over(host, count, spacing, toward, within, seed)
        box = Thing(self.titled(thing))
        box.line = self.line
        node = ast.Constant(0)
        node.lineno = self.line
        for i, mark in enumerate(marks):
            t = i / max(1, count - 1)
            if isinstance(thing, Thing):
                one = thing.clone()
                self.room(sum(len(q.flat()[0]) for q in one.leaves()))
                self.points += sum(len(q.flat()[0]) for q in one.leaves())
                self.count += 1
            else:
                self.frames.append([])
                one = self.use_def(thing, [i][:len(thing.names)], {}, node)
                loose = [q for q in self.frames.pop() if not q.gone and q.home is None and q.holder is None]
                if loose != [one]:
                    raise Fail('the scatter rule must give back exactly one thing')
            much = self.use_def(size, [t], {}, node) if isinstance(size, Def) else size if is_number(size) else self.make_vary(*wants('scatter', 'size', size, 'point')[:2], seed, i, 7)
            if not is_number(much) or much <= 0:
                raise Fail('scatter: size must stay above zero')
            if much != 1:
                self.resize(one, lambda v, k=much: v * k, much)
            by = one.base()
            join(one, mark, by, self.make_vary(-wobble, wobble, seed, i, 9) if wobble else 0, -sink)
            host.held.remove(one)
            one.holder = None
            one.home, one.name = box, str(i + 1)
            box.parts.append(one)
        if isinstance(thing, Thing):
            thing.gone = True
        box.holder, box.joint = host, ('scatter', 0)
        host.held.append(box)
        return box

    def titled(self, thing):
        inner = getattr(getattr(thing, 'body', None), 'func', None)
        return inner.id if isinstance(thing, Def) and thing.single and isinstance(inner, ast.Name) else thing.name

    def along(self, leaf, count, start, end, turn, angle, wobble, seed):
        if not 0 <= start <= end <= 1:
            raise Fail('scatter: start and end go from 0 to 1')
        n, m = leaf.layout
        v = leaf.flat()[0][:n * m].reshape(n, m, 3)
        c = v.mean(1)
        node = ast.Constant(0)
        node.lineno = self.line
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        for i in range(count):
            t = i / max(1, count - 1)
            s = float(np.interp((start + (end - start) * t) * far[-1], far, np.arange(n)))
            k = min(int(s), n - 2)
            ring = v[k] + (v[k + 1] - v[k]) * (s - k)
            middle = c[k] + (c[k + 1] - c[k]) * (s - k)
            way = shapes.unit(c[k + 1] - c[k])
            a = shapes.unit(ring[0] - middle - way * ((ring[0] - middle) @ way))
            b = np.cross(way, a)
            r = math.radians(turn * i + (self.make_vary(-wobble, wobble, seed, i, 3) if wobble else 0))
            out = a * math.cos(r) + b * math.sin(r)
            lean = self.use_def(angle, [t], {}, node) if isinstance(angle, Def) else angle
            lean = math.radians(lean + (self.make_vary(-wobble, wobble, seed, i, 5) if wobble else 0))
            facing = way * math.cos(lean) + out * math.sin(lean)
            yield Mark(leaf, 'along', middle + out * max(0, ((ring - middle) @ out).max()), facing, shapes.unit(np.cross(np.cross(out, way), facing)))

    def over(self, host, count, spacing, toward, within, seed):
        tri, way = [], []
        for q in host.leaves():
            v, f = q.flat()[:2]
            t = shapes.fans(f)
            p = v[t]
            n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
            tri.append(p)
            way.append(n)
        tri, way = np.vstack(tri), np.vstack(way)
        area = np.linalg.norm(way, axis=1)
        if toward is not None:
            area = np.where(shapes.unit(way) @ shapes.unit(wants('scatter', 'toward', toward, 'point3')) >= math.cos(math.radians(within)), area, 0)
        if area.sum() <= 0:
            raise Fail('scatter: no part of the surface faces that way')
        sums, out = np.cumsum(area), []
        for k in range(count * 60):
            self.tick(None)
            i = min(int(np.searchsorted(sums, chance(seed, k, 1) * sums[-1], side='right')), len(sums) - 1)
            a, b = chance(seed, k, 2), chance(seed, k, 3)
            a, b = (1 - a, 1 - b) if a + b > 1 else (a, b)
            p = tri[i, 0] + (tri[i, 1] - tri[i, 0]) * a + (tri[i, 2] - tri[i, 0]) * b
            if all(np.linalg.norm(p - m.at) >= spacing for m in out):
                out.append(Mark(host, 'over', p, way[i]))
            if len(out) == count:
                return out
        raise Fail(f'scatter: only {len(out)} of {count} fit with spacing {spacing}')

    def edit(self, op, things, rule, spot=None, outward=False):
        changed = 0
        for q in [q for t in things for q in t.leaves()]:
            q.bake()
            v, f, *more = q.part
            old = np.array(v, float)
            new, again = rule(old, f)
            changed += int((new != v).any(1).sum())
            q.part = [new, f, *more]
            self.sound(q)
            if (new != v).any():
                far = float(np.linalg.norm(new - v, axis=1).max())
                aside = far * shapes.lean(old, f, q.error) if outward else 0
                kept = min(q.error * shapes.stretch(old, new, f) + aside, q.error + 2 * far)
                q.error = kept + self.asked(lambda: shapes.bulge(old, new, f, again))
        if not changed:
            far = f'; the nearest point is {nearest(things, spot):.0f} mm away' if spot is not None else ''
            raise Fail(f'{op} changed nothing on {things[0].path()}{far}', 'no-effect')
        if spot is not None and changed < 8:
            self.notes.append((self.line, things[0].path(), f'{op} moved only {changed} points; give the thing a smaller step there'))

    def do_push(self, owner, things, at, size, amount, toward=None, edge=None, rough=0):
        stated('push', edge=edge)
        path = np.array(at if isinstance(at, list) else [wants('push', 'at', at, 'point3')], float)
        if isinstance(at, list):
            wants('push', 'at', at, 'points3')
        wants('push', 'amount', amount, 'number'), wants('push', 'rough', rough, 'number')
        size = np.array(size if isinstance(wants('push', 'size', size, 'spread'), tuple) else (size,) * 3, float)
        if len(size) != 3 or not 0 < wants('push', 'edge', edge, 'size') <= 1:
            raise Fail('push: size is one number or three, and edge goes from just above 0 (steep) to 1 (soft)')
        way = None if toward is None else shapes.unit(wants('push', 'toward', toward, 'point3'))

        def share(v):
            p, line = v / size, path / size
            d = np.linalg.norm(p - line[0], axis=1) if len(line) == 1 else np.min([shapes.off_line(p, a, b) for a, b in zip(line, line[1:])], 0)
            if rough:
                d = d + shapes.rough(v, float(size.mean()) / 2) * rough
            much = np.clip((1 - d) / edge, 0, 1)
            return much * much * (3 - 2 * much)

        def rule(v, f):
            much = share(v)
            if way is not None or not much.any():
                where = np.zeros(3) if way is None else way
                return v + (much * amount)[:, None] * where if much.any() else v, lambda p, n: p + (share(p) * amount)[:, None] * where
            n = shapes.normals(v, f)
            lead = n[np.argmax(much)]
            if len(path) == 1:
                where = shapes.unit((much * (n @ lead > 0)) @ n)
                return v + (much * amount)[:, None] * where, lambda p, n: p + (share(p) * amount)[:, None] * where

            def along(p, n, much):
                return p + (much * amount)[:, None] * np.where((n @ lead > 0)[:, None], n, -n)
            return along(v, n, much), lambda p, n: along(p, n, share(p))
        self.edit('push', things, rule, at[0] if isinstance(at, list) else at, way is None)
        return owner

    def do_press(self, owner, things, hits, thick, free=None, link=0, steps=5000, carry=()):
        wants('press', 'steps', steps, 'whole')
        if isinstance(hits, tuple):
            hits = [hits]
        if not isinstance(hits, list) or not hits or not all(isinstance(h, tuple) and len(h) == 3 for h in hits):
            raise Fail('press: hits is (where, by, radius) or a list of them; where is a point, or a list of points for a bar')
        made = []
        for where, by, radius in hits:
            line = wants('press', 'where', where, 'points3') if isinstance(where, list) else [wants('press', 'where', where, 'point3')]
            made.append((line, wants('press', 'by', by, 'point3'), wants('press', 'radius', radius, 'size')))
        if not is_number(link) or link < 0:
            raise Fail('press: link is how far apart touching sheets may drift, 0 or more')
        leaves = [q for t in things for q in t.leaves()]
        for q in leaves:
            q.bake()
        v = np.vstack([np.asarray(q.part[0], float) for q in leaves])
        for line, _, radius in made:
            ends = list(zip(line, line[1:])) or [(line[0], line[0])]
            if min((shapes.off_line(v, np.array(a, float), np.array(b, float)) if a != b else np.linalg.norm(v - np.array(a, float), axis=1)).min() for a, b in ends) < radius:
                raise Fail('press: the tool already touches the sheet before it moves; start it further away')
        many = self.point_rule(thick)(*v.T) if isinstance(thick, Def) else wants('press', 'thick', thick, 'size')
        many = np.broadcast_to(np.asarray(many, float), (len(v),))
        if many.min() <= 0:
            raise Fail('press: thick must stay above zero')
        room = np.full((len(v), 3), 1e6) if free is None else self.spread(self.point_rule(free)(*v.T), len(v))
        if room.min() < 0:
            raise Fail('press: free is how far each point may move along x, y and z, 0 or more')
        self.tick(None, len(v))
        new, bent, facts = press.press([(np.asarray(q.part[0], float), q.part[1]) for q in leaves], made, many, room, link, steps)
        if facts['moved'] < 1e-3:
            raise Fail('press changed nothing; the tool never reached the sheet', 'no-effect')
        self.carry(carry, v, np.vstack(new))
        for q, p, b in zip(leaves, new, bent):
            _, f, *more = q.part
            fields = dict(more[0]) if more else {}
            fields.setdefault('before', np.asarray(q.part[0], float))
            fields['bent'] = np.maximum(fields.get('bent', 0), b)
            q.error *= shapes.stretch(np.asarray(q.part[0], float), p, f)
            q.part = [p, f, fields]
            self.sound(q)
        self.notes.append((self.line, things[0].path(), f"press moved the sheet up to {facts['moved']:.1f} mm; its lengths changed {facts['stretch'] * 100:.2f}% on average and {facts['most'] * 100:.1f}% at worst"))
        return owner

    def carry(self, riders, v, new):
        riders = riders if isinstance(riders, (list, tuple)) else [riders]
        if not all(isinstance(r, Thing) for r in riders):
            raise Fail('press: carry is a thing, or a list of things, that ride on the sheet')
        for rider in riders:
            parts = rider.leaves()
            for q in parts:
                q.bake()
            middle = np.vstack([q.part[0] for q in parts]).mean(0)
            near = np.argsort(((v - middle) ** 2).sum(1))[:80]
            a, b = v[near], new[near]
            u, _, w = np.linalg.svd((a - a.mean(0)).T @ (b - b.mean(0)))
            turn = w.T @ np.diag([1, 1, np.sign(np.linalg.det(w.T @ u.T))]) @ u.T
            for q in parts:
                q.part = [(np.asarray(q.part[0], float) - a.mean(0)) @ turn.T + b.mean(0), *q.part[1:]]

    def do_swell(self, owner, things, by):
        f = self.point_rule(by) if isinstance(by, Def) else lambda x, y, z: wants('swell', 'by', by, 'number')

        def grow(v, n):
            return v + n * np.broadcast_to(np.asarray(f(*v.T), float), (len(v),))[:, None]
        self.edit('swell', things, lambda v, faces: (grow(v, shapes.normals(v, faces)), grow), outward=True)
        return owner

    def do_warp(self, owner, things, rule):
        f = self.point_rule(rule)
        self.edit('warp', things, lambda v, faces: (self.spread(f(*v.T), len(v)), lambda p, n: self.spread(f(*p.T), len(p))))
        return owner

    def do_box(self, owner, things):
        ends = [t.box() for t in things]
        return tuple(np.min([a for a, _ in ends], 0).tolist()), tuple(np.max([b for _, b in ends], 0).tolist())

    def do_volume(self, owner, things):
        return float(sum(shapes.volume(*q.flat()[:2]) for t in things for q in t.leaves()))

    def do_points(self, owner, things):
        return [tuple(p) for t in things for q in t.leaves() for p in np.asarray(q.flat()[0], float).tolist()]

    def do_faces(self, owner, things):
        if len(things[0].leaves()) != 1 or len(things) != 1:
            raise Fail('faces needs one single mesh')
        return [tuple(map(int, q)) for q in things[0].leaves()[0].flat()[1]]

    def do_item(self, owner, things, n):
        parts = things[0].parts if isinstance(owner, Thing) else things
        if not isinstance(n, int) or not 1 <= n <= len(parts):
            raise Fail(f'item counts from 1 to {len(parts)}')
        return parts[n - 1]

    def do_items(self, owner, things, first, last):
        parts = things[0].parts if isinstance(owner, Thing) else things
        if not (isinstance(first, int) and isinstance(last, int) and 1 <= first <= last <= len(parts)):
            raise Fail(f'items counts from 1 to {len(parts)}')
        return Many(parts[first - 1:last])

    def do_move(self, owner, things, by=(0, 0, 0), turn=0, axis='z', about=None):
        wants('move', 'by', by, 'point3'), wants('move', 'turn', turn, 'number')
        if axis not in ('x', 'y', 'z'):
            raise Fail("move: axis is 'x', 'y' or 'z'")
        k, angle, pose = 'xyz'.index(axis), np.radians(float(turn)), np.eye(4)
        if turn:
            if about is None:
                ends = [t.box() for t in things]
                about = (np.min([a for a, _ in ends], 0) + np.max([b for _, b in ends], 0)) / 2
            else:
                about = np.array(wants('move', 'about', about, 'point3'), float)
            i, j = (k + 1) % 3, (k + 2) % 3
            pose[i, i] = pose[j, j] = np.cos(angle)
            pose[j, i], pose[i, j] = np.sin(angle), -np.sin(angle)
            pose[:3, 3] = about - pose[:3, :3] @ about
        pose[:3, 3] += by
        for t in things:
            t.rigid(pose)
        return owner

    def do_scale(self, owner, things, by, about=(0, 0, 0)):
        k = np.array(by if isinstance(wants('scale', 'by', by, 'spread'), tuple) else (by,) * 3, float)
        if len(k) != 3:
            raise Fail('scale needs one number or three')
        c = np.array(wants('scale', 'about', about, 'point3'), float)
        for t in things:
            self.resize(t, lambda v: (v - c) * k + c, float(np.abs(k).max()))
        return owner

    def resize(self, t, change, most):
        t.shape(change)
        for q in t.solids():
            q.error *= most

    def do_mirror(self, owner, things, axis='x', at=0):
        if axis not in ('x', 'y', 'z') or len(things) != 1:
            raise Fail("mirror one thing at a time, on axis 'x', 'y' or 'z'")
        twin, k = things[0].clone(), 'xyz'.index(axis)

        def flip(v):
            v = np.array(v, float)
            v[:, k] = 2 * at - v[:, k]
            return v
        twin.shape(flip, True)
        return self.born(twin)

    def do_copy(self, owner, things):
        if len(things) != 1:
            raise Fail('copy one thing at a time')
        return self.born(things[0].clone())

    def do_remove(self, owner, things):
        for t in list(things):
            t.leave()
            for q in t.whole():
                q.gone = True

    def do_smooth(self, owner, things, times=1, crease=None):
        if wants('smooth', 'times', times, 'whole') > 6:
            raise Fail('smooth: 6 times is the most')
        for q in [q for t in things for q in t.leaves()]:
            q.bake()
            self.room(sum(map(len, q.part[1])) * 4 ** (times - 1))
            self.dropped(q)
            v, f = shapes.smooth(q.part[0], q.part[1], times, crease)
            q.part, q.layout = [v, f], None
            self.points += len(v)
        return owner

    def do_thicken(self, owner, things, by):
        wants('thicken', 'by', by, 'size')
        for q in [q for t in things for q in t.leaves()]:
            q.bake()
            fields = [{k: np.concatenate([x, x]) for k, x in q.part[2].items()}] if len(q.part) > 2 else []
            q.part, q.layout = [*shapes.shell(q.part[0], q.part[1], by), *fields], None
            q.error = shapes.layers(*q.part[:2], q.error)
        return owner

    def dropped(self, q):
        if len(q.part) > 2:
            self.notes.append((self.line, q.path(), f'loses its {", ".join(q.part[2])} here, because the points change'))

    def do_cut(self, owner, things, rule, fill=False):
        wants('cut', 'fill', fill, 'yes')
        f, hits = self.point_rule(rule), 0
        for q in [q for t in things for q in t.leaves()]:
            q.bake()
            made = shapes.cut(q.part[0], q.part[1], f)
            if made is None:
                if not (np.broadcast_to(np.asarray(f(*np.asarray(q.part[0], float).T), float), (len(q.part[0]),)) < 0).all():
                    raise Fail(f'cut would remove all of {q.path()}; it keeps the side where the rule is below zero')
                continue
            v, faces, rim, miss, used, mix = made
            if miss > .1 / self.detail:
                self.notes.append((self.line, q.path(), f'has a cut edge up to {miss:.2g} mm away from the rule; give the thing a smaller step there'))
            fields = [{k: shapes.carry(x, used, mix) for k, x in q.part[2].items()}] if len(q.part) > 2 else []
            q.part, q.layout = [v, faces + (shapes.cap(v, rim) if fill else []), *fields], None
            q.error += miss
            self.points += len(v)
            self.room(0)
            self.sound(q)
            hits += 1
        if not hits:
            raise Fail(f'cut changed nothing on {things[0].path()}', 'no-effect')
        return owner

    def do_mark(self, owner, things, name, at, facing=(0, 0, 1), up=None):
        wants('mark', 'name', name, 'word'), wants('mark', 'at', at, 'point3'), wants('mark', 'facing', facing, 'point3'), up is None or wants('mark', 'up', up, 'point3')
        if len(things) != 1 or not any(facing):
            raise Fail('mark needs one thing and a direction')
        things[0].marks[name] = (np.array(at, float), shapes.unit(facing), None if up is None else shapes.unit(up))
        return owner

    def do_attach(self, owner, things, to, by=None, turn=0, gap=0, sink=0):
        if len(things) != 1 or not isinstance(to, Mark):
            raise Fail('attach one thing to a place, such as pot.top')
        t = things[0]
        if t.holder or t.home:
            raise Fail(f'{t.path()} is already part of {(t.holder or t.home).path()}; detach it first')
        if to.owner.root() is t or to.owner.gone:
            raise Fail('a thing cannot be attached to itself or to something removed')
        by = t.base() if by is None else t.find(by) if isinstance(by, str) else by
        if not isinstance(by, Mark):
            raise Fail('attach: by must name a place on the thing')
        join(t, to, by, wants('attach', 'turn', turn, 'number'), gap - sink)
        return owner

    def do_detach(self, owner, things):
        for t in things:
            if not t.holder:
                raise Fail(f'{t.path()} is not attached')
            t.leave()
            self.frames[-1].append(t)
        return owner

    def do_free(self, owner, things):
        for t in things:
            t.loose = True
        return owner


def plain(value):
    return isinstance(value, (bool, int, float, str)) or isinstance(value, (tuple, list)) and all(map(plain, value)) or isinstance(value, dict) and all(map(plain, value.values()))


class Scope:
    def __init__(self, up=None):
        self.up, self.own = up, {}

    def __contains__(self, k):
        return k in self.own or self.up is not None and k in self.up

    def __getitem__(self, k):
        return self.own[k] if k in self.own else self.up[k]

    def names(self):
        return [*self.own, *(self.up.names() if self.up is not None else [])]


def parse(text):
    if len(text) > 200_000_000:
        raise Fail('the text is too long', 'limit')
    try:
        return ast.parse(text).body
    except SyntaxError as e:
        reason = e.msg
        for theirs, ours in PLAIN:
            reason = reason.replace(theirs, ours)
        f = Fail(f'cannot read this line: {reason}', 'unreadable')
        line = e.lineno or 1
        f.node = ast.Pass(lineno=line)
        if e.offset and e.offset > 0:
            here = text.splitlines()[line - 1] if line <= len(text.splitlines()) else ''
            start = len(here[:e.offset - 1].encode())
            f.node = ast.Pass(lineno=line, col_offset=start, end_lineno=line, end_col_offset=max(start, len(here.encode())))
        raise f from None
    except (MemoryError, RecursionError, ValueError):
        raise Fail('the text is nested too deeply or is not plain text', 'limit') from None
