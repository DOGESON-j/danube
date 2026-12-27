import argparse
import json
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path
from bench import tasks
from bench.trial import program

CONDITIONS = ('none', 'verdicts', 'full')
SECONDS = 120
CLOSING = 1500
CLOSE = 'Your working so far:\n\n{working}\n\nThe time for working is over. Use it to reply now with the whole program in a single code block, and nothing else.'
LEGEND = ('In each answer, measured is the size or gap as built and error is how far it may be off. change is what must be added to measured to meet the limit: '
          'more than zero to grow it, less than zero to shrink it. between holds the two points measured between, the first on the first thing.')


def ask(url, model, messages, seed, think, options):
    body = {'model': model, 'messages': messages, 'stream': False, 'think': think, 'options': {**options, 'seed': seed}}
    call = urllib.request.Request(f'{url}/api/chat', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    with urllib.request.urlopen(call, timeout=3600) as reply:
        got = json.load(reply)
    return {'reply': got['message']['content'], 'thought': got['message'].get('thinking', ''), 'in': got['prompt_eval_count'], 'out': got['eval_count'], 'stopped': got.get('done_reason'), 'seconds': round(got['eval_duration']/1e9, 1)}


def closed(url, model, messages, seed, options, cut):
    working = '\n\n'.join(part for part in (cut['thought'], cut['reply']) if part)
    asked = {**messages[-1], 'content': messages[-1]['content'] + '\n\n' + CLOSE.format(working=working)}
    end = ask(url, model, [*messages[:-1], asked], seed, False, {**options, 'num_predict': CLOSING})
    return {**end, 'thought': working, 'in': cut['in'], 'out': cut['out'] + end['out'], 'reread': end['in'], 'cut': True, 'seconds': round(cut['seconds'] + end['seconds'], 1)}


def answer(url, model, messages, seed, think, options):
    got = ask(url, model, messages, seed, think, options)
    return closed(url, model, messages, seed, options, got) if think and got['stopped'] == 'length' else got


def judged(text, task):
    try:
        run = subprocess.run([sys.executable, '-m', 'bench.trial'], input=json.dumps({'text': text, 'task': task}), capture_output=True, text=True, timeout=SECONDS, cwd=Path(__file__).parent.parent)
    except subprocess.TimeoutExpired:
        return {'state': 'slow'}
    return json.loads(run.stdout) if run.returncode == 0 else {'state': 'broken', 'error': run.stderr[-2000:]}


def won(result):
    return result['state'] == 'built' and all(result['truth'])


def lines(rows):
    return '\n'.join(json.dumps(r) for r in rows)


def feedback(result, condition):
    state = result['state']
    if state == 'refused':
        told = 'Danube refused the program, so nothing was built. The mistakes:\n' + lines(result['faults'])
    elif state == 'unnamed':
        told = 'The program was built, but no thing at the top level has the name: ' + ', '.join(result['lost'])
    elif state == 'slow':
        told = f'The program was stopped because it ran for more than {SECONDS} seconds.'
    elif state == 'broken':
        told = 'The program could not be built or measured.'
    else:
        told = 'The program was built. The lowest and highest corner of each thing:\n' + lines(result['parts'])
        if condition == 'verdicts':
            told += '\n\nEach fact was checked:\n' + lines({k: c[k] for k in ('claim', 'verdict')} for c in result['claims'])
        if condition == 'full':
            told += f'\n\nEach fact was checked. {LEGEND}\n' + lines(result['claims'])
    return told + '\n\nNot every fact in the task is true yet. Reply with the whole corrected program in a single code block, and nothing else.'


def seed(*key):
    return zlib.crc32(json.dumps(key).encode())


def attempt(asked, messages, task, number, key):
    got = answer(asked.url, asked.model, messages, seed(*key, number), asked.think, {'temperature': asked.temperature, 'num_ctx': 16384, 'num_predict': asked.longest})
    return {**got, 'round': number, 'result': judged(program(got['reply']), task)}


def opening(task):
    return [{'role': 'system', 'content': tasks.guide()}, {'role': 'user', 'content': tasks.brief(task)}]


def spent(rounds):
    return sum(r['in'] + r['out'] for r in rounds)


def solved(rounds, budget):
    return won(rounds[-1]['result']) and spent(rounds) <= budget


def follow(asked, task, repeat, first, condition):
    rounds = [first]
    while not won(rounds[-1]['result']) and spent(rounds) + first['in'] < asked.budget:
        told = feedback(rounds[-1]['result'], condition)
        messages = opening(task) + [{'role': 'assistant', 'content': rounds[-1]['reply']}, {'role': 'user', 'content': told}]
        rounds.append({'told': told, **attempt(asked, messages, task, len(rounds) + 1, (task['id'], repeat))})
    return {'task': task['id'], 'repeat': repeat, 'condition': condition, 'model': asked.model, 'think': asked.think, 'budget': asked.budget, 'won': solved(rounds, asked.budget), 'spent': spent(rounds), 'rounds': rounds}


def main():
    ask_for = argparse.ArgumentParser()
    ask_for.add_argument('out', type=Path)
    ask_for.add_argument('--tasks', default='tasks')
    ask_for.add_argument('--model', default='qwen3.5:9b-q4_K_M')
    ask_for.add_argument('--url', default='http://127.0.0.1:11434')
    ask_for.add_argument('--repeats', type=int, default=3)
    ask_for.add_argument('--budget', type=int, default=20000)
    ask_for.add_argument('--longest', type=int, default=1500)
    ask_for.add_argument('--think', action='store_true')
    ask_for.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=CONDITIONS)
    ask_for.add_argument('--temperature', type=float, default=0.6)
    asked = ask_for.parse_args()
    done = {(r['task'], r['repeat'], r['condition']): r for r in map(json.loads, asked.out.read_text().splitlines())} if asked.out.exists() else {}
    for repeat in range(asked.repeats):
        for task in tasks.load(asked.tasks):
            left = [c for c in asked.conditions if (task['id'], repeat, c) not in done]
            if not left:
                continue
            earlier = next((r['rounds'][0] for (t, n, _), r in done.items() if (t, n) == (task['id'], repeat)), None)
            first = earlier or attempt(asked, opening(task), task, 1, (task['id'], repeat))
            for condition in left:
                row = follow(asked, task, repeat, first, condition)
                with asked.out.open('a') as out:
                    out.write(json.dumps(row) + '\n')
                print(repeat, task['id'], condition, 'won' if row['won'] else 'lost', len(row['rounds']), row['spent'], [r['result']['state'] for r in row['rounds']], flush=True)


if __name__ == '__main__':
    main()
