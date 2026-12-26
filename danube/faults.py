import difflib
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Fault:
    kind: str
    text: str
    line: int
    column: int | None = None
    end_line: int | None = None
    end_column: int | None = None
    source: str = ''
    file: str | None = None
    setting: str | None = None
    wanted: str | None = None
    got: str | None = None
    near: tuple = ()
    trail: tuple = ()

    def __str__(self):
        return f'line {self.line}: {self.text}' + ''.join(f', in {name} used on line {line}' + (f' of {file}' if file else '') for name, line, file in self.trail)

    def facts(self):
        out = {k: x for k, x in asdict(self).items() if x not in (None, '', ())}
        if self.trail:
            out['trail'] = [{'name': name, 'line': line, **({'file': file} if file else {})} for name, line, file in self.trail]
        return out


class DanubeError(Exception):
    def __init__(self, faults):
        self.faults = tuple(faults)
        super().__init__('\n'.join(map(str, self.faults)))

    def shown(self):
        alike = {}
        for f in self.faults:
            alike.setdefault((f.text, f.file, f.trail), []).append(f)
        out = []
        for first, *rest in alike.values():
            where = f' (also on line {", ".join(map(str, sorted({f.line for f in rest})))})' if rest else ''
            out += [f'{first}{where}'] + ([f'    {first.source}'] if first.source else [])
        return '\n'.join(out)


def close(word, known):
    return tuple(difflib.get_close_matches(word, sorted(set(known)), 3, .76))


def perhaps(near):
    return f'; did you mean {" or ".join(near)}?' if near else ''


def characters(line, offset):
    return len(line.encode()[:offset].decode(errors='ignore'))


def located(fail, text, line):
    node, lines = fail.node, text.splitlines()
    spot = {'line': getattr(node, 'lineno', None) or line}
    here = lines[spot['line'] - 1] if 0 < spot['line'] <= len(lines) else ''
    if getattr(node, 'col_offset', None) is not None:
        start, end_line, last = characters(here, node.col_offset), node.end_lineno, node.end_col_offset
        if hasattr(node, 'body') and isinstance(node.body, list) or not 0 < end_line <= len(lines):
            end_line, last = spot['line'], len(here.encode())
        end = characters(lines[end_line - 1], last)
        spot.update(column=start + 1, end_line=end_line, end_column=end + 1)
        here = here[start:end] if end_line == spot['line'] else here[start:]
    return {**spot, 'source': here.strip()[:120]}


def fault(fail, text, line=0):
    known = {k: x for k, x in fail.facts.items() if k in ('setting', 'wanted', 'got', 'near')}
    return Fault(fail.kind, str(fail), **located(fail, text if fail.source is None else fail.source, line), file=fail.file, trail=tuple(fail.trail), **known)
