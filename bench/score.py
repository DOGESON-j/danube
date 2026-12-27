import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from bench.run import CONDITIONS, won

NAMES = {'none': 'no claims', 'verdicts': 'true or false only', 'full': 'full feedback'}
DRAWS = 10000


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def complete(rows):
    seen = Counter((r['task'], r['repeat']) for r in rows)
    return [r for r in rows if seen[r['task'], r['repeat']] == len(CONDITIONS)]


def spent(row, side):
    return sum(r[side] for r in row['rounds'])


def summary(rows):
    wins = [r for r in rows if r['won']]
    total = {side: sum(spent(r, side) for r in rows) for side in ('in', 'out')}
    longest = max((len(r['rounds']) for r in rows), default=0)
    return {'runs': len(rows), 'won': len(wins), 'rate': len(wins)/len(rows), 'by_round': [sum(len(r['rounds']) <= k for r in wins) for k in range(1, longest + 1)],
            'open': len(rows) - sum(won(r['rounds'][0]['result']) for r in rows), 'later': sum(len(r['rounds']) > 1 for r in wins),
            'cut': sum(one.get('cut', False) for r in rows for one in r['rounds']), 'reread': sum(one.get('reread', 0) for r in rows for one in r['rounds']),
            'rounds': sum(len(r['rounds']) for r in wins)/len(wins) if wins else None,
            'tokens_per_win': sum(total.values())/len(wins) if wins else None, 'out_per_win': total['out']/len(wins) if wins else None, 'tokens': total}


def spread(rows, measure, one, two):
    chosen = sorted({r['task'] for r in rows})
    table = {(t, c): [r for r in rows if r['task'] == t and r['condition'] == c] for t in chosen for c in (one, two)}
    rng, found = np.random.default_rng(0), []
    for _ in range(DRAWS):
        drawn = rng.choice(chosen, len(chosen))
        a, b = (measure([r for t in drawn for r in table[t, c]]) for c in (one, two))
        found.append(b - a if a is not None and b is not None else np.nan)
    return [float(x) for x in np.nanpercentile(found, [2.5, 97.5])]


def rate(rows):
    return sum(r['won'] for r in rows)/len(rows)


def cost(rows):
    wins = sum(r['won'] for r in rows)
    return sum(spent(r, 'in') + spent(r, 'out') for r in rows)/wins if wins else None


def agreement(rows):
    seen = Counter()
    for r in rows:
        for one in r['rounds'][(0 if r['condition'] == 'none' else 1):]:
            if one['result']['state'] == 'built':
                seen.update(zip((c['verdict'] for c in one['result']['claims']), one['result']['truth']))
    return seen


def number(x, places=0):
    return 'none' if x is None else f'{x:,.{places}f}'


def report(rows):
    rows = complete(rows)
    by = {c: [r for r in rows if r['condition'] == c] for c in CONDITIONS}
    every = {c: summary(by[c]) for c in CONDITIONS}
    out = ['| | ' + ' | '.join(NAMES[c] for c in CONDITIONS) + ' |', '|---|' + '---|'*len(CONDITIONS)]
    def line(name, tell):
        out.append(f'| {name} | ' + ' | '.join(tell(every[c]) for c in CONDITIONS) + ' |')
    line('Solved', lambda s: f'{s["won"]} of {s["runs"]} ({s["rate"]:.0%})')
    line('Solved after a failed first try', lambda s: f'{s["later"]} of {s["open"]}')
    line('Solved by round 1, 2, 3 …', lambda s: ', '.join(map(str, s['by_round'])))
    line('Average rounds, solved runs only', lambda s: number(s['rounds'], 2))
    line('Tokens per solved run, failures included', lambda s: number(s['tokens_per_win']))
    line('Of those, tokens written by the model', lambda s: number(s['out_per_win']))
    line('Replies closed at the thinking limit', lambda s: str(s['cut']))
    line('Tokens of working read again, not counted above', lambda s: number(s['reread']))
    out += ['', '| Difference | Solved | 95% range | Tokens per solved run | 95% range |', '|---|---|---|---|---|']
    for one, two in (('none', 'verdicts'), ('verdicts', 'full'), ('none', 'full')):
        low, high = spread(rows, rate, one, two)
        less, more = spread(rows, cost, one, two)
        a, b = cost(by[one]), cost(by[two])
        out.append(f'| {NAMES[two]} minus {NAMES[one]} | {100*(rate(by[two]) - rate(by[one])):+.0f} points | {100*low:+.0f} to {100*high:+.0f} | {number(b - a) if a and b else "none"} | {number(less)} to {number(more)} |')
    out += ['', '| Task | ' + ' | '.join(NAMES[c] for c in CONDITIONS) + ' |', '|---|' + '---|'*len(CONDITIONS)]
    for t in dict.fromkeys(r['task'] for r in rows):
        cells = [[r for r in by[c] if r['task'] == t] for c in CONDITIONS]
        out.append(f'| {t} | ' + ' | '.join(f'{sum(r["won"] for r in x)} of {len(x)}' for x in cells) + ' |')
    states = {c: Counter(one['result']['state'] for r in by[c] for one in r['rounds']) for c in CONDITIONS}
    out += ['', '| What came of each program | ' + ' | '.join(NAMES[c] for c in CONDITIONS) + ' |', '|---|' + '---|'*len(CONDITIONS)]
    for state in sorted({s for x in states.values() for s in x}):
        out.append(f'| {state} | ' + ' | '.join(str(states[c][state]) for c in CONDITIONS) + ' |')
    out += ['', '| Danube said | checker: true | checker: false |', '|---|---|---|']
    seen = agreement(rows)
    for verdict in ('true', 'false', "can't tell"):
        out.append(f'| {verdict} | {seen[verdict, True]} | {seen[verdict, False]} |')
    return '\n'.join(out)


if __name__ == '__main__':
    print(report(load(sys.argv[1])))
