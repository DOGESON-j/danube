# Does feedback from claims help a weak model?

Danube can check a program's claims about size, gap and position. This benchmark asks if telling a model the answers helps it get a shape right, and if the full answer helps more than a plain true or false.

These rules, the 16 tasks and the scoring were fixed before any model was run on the 16 tasks. The result is published whichever way it comes out: [it did not help this model](results/README.md).

## The three conditions

After each failed try the model gets its last program back with feedback. Every condition gets the lowest and highest corner of each thing, or the mistakes if the program was refused.

| Condition | Added to the feedback |
|---|---|
| no claims | nothing |
| true or false only | each fact in the task, with the verdict |
| full feedback | each fact, with the verdict, the measured value, its error, the change needed, the two nearest points, and the reason when Danube can't tell |

Everything else is the same: model, guide, task text, seeds, and token budget. The three conditions share one first try for each task and repeat, because no feedback has been given yet.

## The setup

- Model: `qwen3.5:9b-q4_K_M` run locally with Ollama, thinking on, temperature 0.6, context 16,384.
- 16 tasks, 3 repeats, 3 conditions: 144 runs.
- Budget: 20,000 tokens for each run, read and written. A run stops when it is solved or when another try would not fit. A solution that goes over the budget counts as a failure.
- Each try sends the guide, the task, the last program and the last feedback, not the whole history.
- Thinking stops at 4,000 tokens. If a reply is cut off there, the model is given its own working and must write the program from it, in at most 1,500 tokens. That working is counted once, when it is written. The tokens read again are reported apart.

## Who decides if a run is solved

`check.py` decides, not Danube's claims. It measures the finished meshes with its own geometry code. A run is solved when every fact in the task is true.

## How the setup was chosen

Only the 4 practice tasks and only the "no claims" condition were used. The aim was a setup that solves some runs but not all.

| Setup | Solved |
|---|---|
| thinking off | 1 of 12 |
| thinking on, replies cut off at 6,000 tokens | 6 of 12 |
| thinking on, closed at 4,000 tokens | 7 of 12 |

The second setup often ran out of tokens before it wrote a program. The third is the one used.

## What will be compared

The main question is the share of runs solved with full feedback against no claims. Full feedback counts as helping only if the 95% range of that difference is above zero. The range comes from drawing whole tasks again 10,000 times, because repeats of one task are alike.

Also reported: true or false only against each of the others, rounds to a solution, tokens for each solved run with failures included, runs solved after a failed first try, results for each task, and how often Danube and the checker agree.

## Limits

- The facts are given by the task and the claims are written by the benchmark. This tests if feedback helps, not if a model can write good claims.
- Every condition is told that not every fact is true yet, and a run stops as soon as the checker is satisfied. Without the checker, a model with no claims would not know when to stop, so this favours "no claims".
- The checker has its own geometry code but uses the meshes Danube built. It would not see a mistake in the building itself.
- One small model, 16 tasks, 3 repeats. A small difference will not show.
- The tasks were written by the people who make Danube.

## Run it

```
python3 -m bench.run out.jsonl --think --longest 4000 --budget 20000 --repeats 3
python3 -m bench.score out.jsonl
```

A stopped run goes on where it left off when the same command is given again.
