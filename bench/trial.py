import json
import re
import sys
from bench import check
from danube.claims import Claim, answer
from danube.faults import DanubeError
from danube.program import build
from danube.report import short
from danube.things import Thing


def program(reply):
    found = re.findall(r'```[a-z]*\n(.*?)(?:```|$)', reply, re.S)
    return max(found, key=len) if found else reply


def trial(text, task):
    try:
        made = build(text)
    except DanubeError as e:
        return {'state': 'refused', 'faults': [f.facts() for f in e.faults]}
    lost = [n for n in task['things'] if not isinstance(made.names.get(n), Thing) or not made.names[n].solids() or made.names[n].gone]
    if lost:
        return {'state': 'unnamed', 'lost': lost}
    things = {n: made.names[n] for n in task['things']}
    answers = [answer(Claim(0, things[a], relation, things.get(b), limits)).facts() for a, relation, b, limits in task['facts']]
    boxes = {n: [q.flat()[0] for q in t.solids()] for n, t in things.items()}
    parts = [{'name': n, 'low': [min(float(v[:, k].min()) for v in vs) for k in range(3)], 'high': [max(float(v[:, k].max()) for v in vs) for k in range(3)]} for n, vs in boxes.items()]
    return short({'state': 'built', 'truth': [check.holds(f, things) for f in task['facts']], 'claims': [{k: x for k, x in a.items() if k != 'line'} for a in answers], 'parts': parts})


if __name__ == '__main__':
    given = json.load(sys.stdin)
    print(json.dumps(trial(given['text'], given['task'])))
