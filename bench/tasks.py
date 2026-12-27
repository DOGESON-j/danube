import json
from pathlib import Path

HERE = Path(__file__).parent


def words(fact):
    thing, relation, other, limits = fact
    if relation == 'spans':
        ends = [f'{side} {limits[k]}' for k, side in (('low', 'at least'), ('high', 'at most')) if k in limits]
        return f'the size of {thing} along {limits["axis"]} is {" and ".join(ends)}'
    if relation == 'inside':
        return f'{thing} lies wholly inside {other}'
    return f'the gap between {thing} and {other} is ' + (f'at most {limits["within"]}' if relation == 'touches' else f'at least {limits["by"]}')


def brief(task):
    return f'{task["text"]}\n\nThings to name: {", ".join(task["things"])}\n\nFacts that must be true:\n' + '\n'.join(f'- {words(f)}' for f in task['facts'])


def load(name):
    return json.loads((HERE / f'{name}.json').read_text())


def reference(task):
    return (HERE / 'answers' / f'{task["id"]}.danube').read_text()


def guide():
    return (HERE / 'guide.md').read_text()
