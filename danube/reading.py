import ast
from .faults import close, perhaps
from .things import Fail

STATEMENTS = (ast.Assign, ast.AugAssign, ast.Expr, ast.For, ast.While, ast.If, ast.FunctionDef, ast.Return, ast.Break, ast.Continue, ast.Pass)
VALUES = (ast.Constant, ast.Name, ast.List, ast.Tuple, ast.Dict, ast.UnaryOp, ast.BinOp, ast.Compare, ast.BoolOp, ast.IfExp, ast.Lambda, ast.ListComp, ast.GeneratorExp,
          ast.Subscript, ast.Slice, ast.Attribute, ast.Call, ast.Starred)
SIGNS = {ast.UnaryOp: (ast.Not, ast.USub, ast.UAdd), ast.BinOp: (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)}
ORDER = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
CALLED = {'JoinedStr': 'an f-string', 'AnnAssign': 'a type on a name', 'NamedExpr': ':=', 'ListComp': 'a list rule', 'ClassDef': 'class', 'AsyncFunctionDef': 'async', 'ImportFrom': 'import',
          'DictComp': 'a table built by a loop', 'SetComp': 'a set', 'Set': 'a set'}


def foreign(node):
    name = type(node).__name__
    return Fail(f'{CALLED.get(name, name.lower())} is not part of Danube', 'not-danube')


def misfit(name, takes, count, named):
    names, required, many, free = takes
    unknown = next((k for k in named if k not in names), None)
    if unknown is not None and not free:
        near = close(unknown, names)
        return Fail(f'{name} has no setting {unknown}{perhaps(near) or "; it has " + ", ".join(names)}', 'unknown-setting', setting=unknown, near=near)
    if count > len(names) and not many:
        return Fail(f'{name} takes {len(names)} settings, not {count}', 'too-many-settings')
    twice = next((k for k in names[:count] if k in named), None)
    if twice is not None and not many:
        return Fail(f'{name}: {twice} was given twice', 'given-twice', setting=twice)
    missing = [k for k in names[count:] if k in required and k not in named]
    if missing:
        return Fail(f'{name} needs {", ".join(missing)}', 'missing-setting', setting=missing[0])
    return None


class Reader:
    def __init__(self, body, words, verbs, takes):
        self.words, self.verbs, self.takes, self.found, self.told = words, verbs, takes, [], set()
        self.nodes = [n for part in body for n in ast.walk(part)]
        stored = [n.id for n in self.nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)] + [n.arg for n in self.nodes if isinstance(n, ast.arg)]
        defs = [n for n in self.nodes if isinstance(n, ast.FunctionDef)]
        self.given = {*stored, *(n.name for n in defs)}
        self.defs = {n.name: n for n in defs if n.name not in stored and sum(d.name == n.name for d in defs) == 1}
        self.spills = any(isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name) and n.value.func.id == 'use' for n in self.nodes)
        self.uses = any(isinstance(n, ast.Name) and n.id == 'use' for n in self.nodes)
        self.keys = {n.value for n in self.nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.walk(body)
        self.found.sort(key=lambda e: (e.node.lineno, e.node.col_offset))

    def say(self, node, fail):
        fail.node = node
        self.found.append(fail)

    def walk(self, body):
        left = [(n, False, False) for n in body]
        while left:
            node, inside, looped = left.pop()
            if isinstance(node, ast.stmt) and not isinstance(node, STATEMENTS) or isinstance(node, ast.expr) and not isinstance(node, VALUES):
                self.say(node, foreign(node))
                continue
            getattr(self, f'read_{type(node).__name__}', lambda *_: None)(node, inside, looped)
            if isinstance(node, (ast.FunctionDef, ast.Lambda)):
                left.extend((n, False, False) for n in node.args.defaults)
                left.extend((n, True, False) for n in (node.body if isinstance(node.body, list) else [node.body]))
            else:
                again = looped or isinstance(node, (ast.For, ast.While))
                left.extend((n, inside, again) for n in ast.iter_child_nodes(node))

    def read_Constant(self, node, *_):
        if not isinstance(node.value, (int, float, str, bool, type(None))):
            self.say(node, Fail('that kind of value is not part of Danube', 'not-danube'))

    def read_Name(self, node, *_):
        name = node.id
        if isinstance(node.ctx, ast.Store):
            if name in self.words or name == 'pi':
                self.say(node, Fail(f'{name} is already a Danube word; pick another name', 'taken-name'))
        elif not (self.spills or name in self.given or name in self.words or name == 'pi' or name in self.told):
            self.told.add(name)
            near = close(name, [*self.given, *self.words])
            self.say(node, Fail(f'{name} is not known here{perhaps(near)}', 'unknown-name', got=name, near=near))

    def read_FunctionDef(self, node, *_):
        if node.name in self.words or node.name in self.verbs:
            self.say(node, Fail(f'{node.name} is already a Danube word; pick another name', 'taken-name'))
        if node.decorator_list:
            self.say(node, Fail('@ is not part of Danube', 'not-danube'))
        self.read_Lambda(node)

    def read_Lambda(self, node, *_):
        if node.args.vararg or node.args.kwarg or node.args.kwonlyargs or node.args.posonlyargs:
            self.say(node, Fail('settings must be plain names', 'not-danube'))

    def read_UnaryOp(self, node, *_):
        if not isinstance(node.op, SIGNS[type(node)]):
            self.say(node, Fail('that operator is not part of Danube', 'not-danube'))

    read_BinOp = read_UnaryOp

    def read_AugAssign(self, node, *_):
        if not isinstance(node.op, SIGNS[ast.BinOp]):
            self.say(node, Fail('that operator is not part of Danube', 'not-danube'))

    def read_Compare(self, node, *_):
        if not all(isinstance(op, ORDER) for op in node.ops):
            self.say(node, Fail('use < <= > >= == != to compare', 'not-danube'))

    def read_Subscript(self, node, *_):
        if isinstance(node.ctx, ast.Store):
            self.say(node, Fail('only a plain name can be set', 'not-danube'))
        elif isinstance(node.slice, ast.Slice) and node.slice.step:
            self.say(node, Fail('steps in a slice are not part of Danube', 'not-danube'))

    def read_Attribute(self, node, *_):
        if isinstance(node.ctx, ast.Store):
            self.say(node, Fail('only a plain name can be set', 'not-danube'))

    def read_Dict(self, node, *_):
        if None in node.keys:
            self.say(node, Fail('** is not part of Danube', 'not-danube'))

    def read_For(self, node, *_):
        if node.orelse:
            self.say(node, Fail('else after a loop is not part of Danube', 'not-danube'))

    read_While = read_For

    def read_Return(self, node, inside, looped):
        if not inside:
            self.say(node, Fail('return needs a def around it', 'misplaced'))

    def read_Break(self, node, inside, looped):
        if not looped:
            self.say(node, Fail(f'{type(node).__name__.lower()} needs a loop around it', 'misplaced'))

    read_Continue = read_Break

    def read_Call(self, node, *_):
        if any(k.arg is None for k in node.keywords):
            return self.say(node, Fail('** is not part of Danube', 'not-danube'))
        takes = None
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in self.words and name not in self.given:
                takes = self.takes(name, self.words[name])
            elif name in self.defs and not self.spills:
                takes = def_takes(self.defs[name].args)
        elif isinstance(node.func, ast.Attribute) and not self.uses and node.func.attr not in self.keys and node.func.attr != 'append':
            name = node.func.attr
            if name not in self.verbs:
                near = close(name, self.verbs)
                return self.say(node, Fail(f'{name} is not a word{perhaps(near) or "; the words are " + ", ".join(sorted(self.verbs))}', 'unknown-word', got=name, near=near))
            takes = self.takes(name, self.verbs[name])
        if takes and not any(isinstance(a, ast.Starred) for a in node.args):
            wrong = misfit(name, takes, len(node.args), [k.arg for k in node.keywords])
            if wrong:
                self.say(pointed(node, wrong, takes), wrong)


def def_takes(args):
    names = [a.arg for a in args.args]
    return names, set(names[:len(names) - len(args.defaults)]), False, False


def pointed(node, fail, takes):
    setting = fail.facts.get('setting')
    if setting is None or not isinstance(node, ast.Call):
        return node
    for k in node.keywords:
        if k.arg == setting:
            return k
    if takes and setting in takes[0] and takes[0].index(setting) < len(node.args) and not any(isinstance(a, ast.Starred) for a in node.args):
        return node.args[takes[0].index(setting)]
    return node


def mistakes(body, words, verbs, takes):
    return Reader(body, words, verbs, takes).found
