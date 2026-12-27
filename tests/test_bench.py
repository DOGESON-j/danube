import numpy as np
import pytest
from bench import check, run, score, tasks
from bench.trial import program, trial
from danube.program import build

EVERY = tasks.load('practice') + tasks.load('tasks')
BALL = '{0} = surface(lambda u, v: ({1} + {2}*cos(u)*sin(v), {2}*sin(u)*sin(v), {2}*cos(v)), u=(0, 2*pi), v=(0, pi))\n'


def things(text):
    return build(text).names


@pytest.mark.parametrize('task', EVERY, ids=lambda t: t['id'])
def test_every_task_can_be_solved(task):
    got = trial(tasks.reference(task), task)
    assert got['state'] == 'built' and all(got['truth'])
    assert {c['verdict'] for c in got['claims']} == {'true'}


@pytest.mark.parametrize('far, gap', [(50, 10), (45, 5), (35, 0)])
def test_the_checker_measures_gaps_without_danube(far, gap):
    made = things(BALL.format('a', 0, 20) + BALL.format('b', far, 20))
    found = check.gap(check.corners(made['a'].solids()), check.corners(made['b'].solids()))
    assert found == pytest.approx(gap, abs=0.25)


def test_the_checker_finds_edges_nearest_each_other():
    made = things('a = sweep([(0, 0, 0), (0, 0, 10)], outline=[(-5, -5), (5, -5), (5, 5), (-5, 5)], smooth=False)\n'
                  'b = a.copy()\nb.move(turn=45, axis="z", about=(0, 0, 0))\nb.move(turn=45, axis="x", about=(0, 0, 0))\nb.move((30, 0, 0))')
    a, b = (check.corners(made[n].solids()) for n in 'ab')
    grid = np.linspace(0, 1, 41)
    weights = np.array([(1 - s, s*(1 - t), s*t) for s in grid for t in grid])
    p, q = (np.einsum('wk,nkc->nwc', weights, x).reshape(-1, 3) for x in (a, b))
    dense = min(float(np.linalg.norm(q - k, axis=1).min()) for k in p)
    assert check.gap(a, b) == pytest.approx(dense, abs=0.3) and check.gap(a, b) <= dense + 1e-9


def test_the_checker_knows_inside_from_outside():
    made = things(BALL.format('a', 0, 20) + BALL.format('b', 5, 5) + BALL.format('c', 40, 5) + BALL.format('d', 20, 5))
    assert [check.holds([n, 'inside', 'a', {}], made) for n in 'bcd'] == [True, False, False]


def test_feedback_differs_only_in_what_it_says_about_claims():
    task = EVERY[0]
    result = trial(tasks.reference(task).replace('51', '61'), task)
    none, verdicts, full = (run.feedback(result, c) for c in run.CONDITIONS)
    start, end = none.split('\n\n')
    assert all(t.startswith(start) and t.endswith(end) for t in (verdicts, full))
    assert 'false' not in none and '"verdict": "false"' in verdicts and 'change' not in verdicts and '"change": -' in full


def test_refused_programs_get_the_same_feedback_everywhere():
    result = trial('slab = nothing', EVERY[0])
    assert result['state'] == 'refused' and len({run.feedback(result, c) for c in run.CONDITIONS}) == 1


def test_code_is_taken_from_a_reply():
    assert program('Here:\n```python\na = 1\n```\nDone') == 'a = 1\n' and program('a = 1') == 'a = 1'


def tries(*solved, cut=False):
    return [{'in': 90, 'out': 10, 'cut': cut, 'reread': 50*cut, 'result': {'state': 'built', 'truth': [x]}} for x in solved]


def test_failures_count_towards_the_cost_of_a_success():
    rows = [{'task': 't', 'repeat': k, 'condition': 'none', 'won': won, 'rounds': tries(*[False]*(n - 1), won)} for k, (won, n) in enumerate([(True, 2), (False, 5)])]
    got = score.summary(rows)
    assert (got['rate'], got['rounds'], got['tokens_per_win'], got['by_round']) == (0.5, 2, 700, [0, 1, 1, 1, 1])


def test_wins_on_the_first_try_are_told_apart_from_later_ones():
    kinds = [tries(True), tries(False, True, cut=True), tries(False, False)]
    got = score.summary([{'won': r[-1]['result']['truth'][0], 'rounds': r} for r in kinds])
    assert (got['won'], got['later'], got['open'], got['cut'], got['reread']) == (2, 1, 2, 2, 100)


def replies(monkeypatch, *given):
    heard, left = [], list(given)

    def ask(url, model, messages, seed, think, options):
        heard.append((messages, think, options))
        return left.pop(0)
    monkeypatch.setattr(run, 'ask', ask)
    return heard


CUT = {'reply': '', 'thought': 'the radius is 8', 'in': 900, 'out': 4000, 'stopped': 'length', 'seconds': 200.0}
ENDED = {'reply': '```\nrod = 1\n```', 'thought': '', 'in': 5000, 'out': 100, 'stopped': 'stop', 'seconds': 5.0}
BRIEF = [{'role': 'user', 'content': 'make a rod'}]


def test_a_reply_cut_off_while_thinking_is_closed_from_its_own_working(monkeypatch):
    heard = replies(monkeypatch, CUT, ENDED)
    got = run.answer('', '', BRIEF, 1, True, {'num_predict': 4000})
    messages, think, options = heard[1]
    assert got['reply'] == ENDED['reply'] and got['cut']
    assert 'make a rod' in messages[-1]['content'] and 'the radius is 8' in messages[-1]['content']
    assert not think and options['num_predict'] == run.CLOSING


def test_working_is_counted_once(monkeypatch):
    replies(monkeypatch, CUT, ENDED)
    got = run.answer('', '', BRIEF, 1, True, {})
    assert (got['in'], got['out'], got['reread']) == (900, 4100, 5000)


def test_a_finished_reply_is_left_alone(monkeypatch):
    heard = replies(monkeypatch, ENDED)
    assert run.answer('', '', BRIEF, 1, True, {}) == ENDED and len(heard) == 1
