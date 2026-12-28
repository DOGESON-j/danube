# Result, 28 December 2026: feedback from claims did not help this model

All 144 runs finished. With no claims the model solved 11 of 48 runs, with true or false 8 of 48, and with full feedback 10 of 48. Full feedback minus no claims is -2 points, with a 95% range from -13 to +10. By the rule fixed beforehand, full feedback does not count as helping.

This does not show that feedback is useless. The range is wide enough to hide a real gain or loss of about 10 points.

Danube's own answers held up. It gave 4,569 definite answers and the separate checker agreed with every one. In 404 cases it said that it can't tell.

## Tables

| | no claims | true or false only | full feedback |
|---|---|---|---|
| Solved | 11 of 48 (23%) | 8 of 48 (17%) | 10 of 48 (21%) |
| Solved after a failed first try | 6 of 43 | 3 of 43 | 5 of 43 |
| Solved by round 1, 2, 3 … | 5, 5, 7, 9, 11, 11, 11 | 5, 6, 7, 8, 8, 8, 8 | 5, 7, 9, 10, 10, 10 |
| Average rounds, solved runs only | 2.64 | 1.75 | 1.90 |
| Tokens per solved run, failures included | 82,132 | 113,720 | 93,625 |
| Of those, tokens written by the model | 54,684 | 72,056 | 54,188 |
| Replies closed at the thinking limit | 103 | 101 | 101 |
| Tokens of working read again, not counted above | 554,246 | 564,927 | 621,191 |

| Difference | Solved | 95% range | Tokens per solved run | 95% range |
|---|---|---|---|---|
| true or false only minus no claims | -6 points | -15 to +2 | 31,589 | -16,267 to 244,403 |
| full feedback minus true or false only | +4 points | -6 to +17 | -20,096 | -244,174 to 73,890 |
| full feedback minus no claims | -2 points | -13 to +10 | 11,493 | -81,097 to 139,135 |

| Task | no claims | true or false only | full feedback |
|---|---|---|---|
| ladder | 0 of 3 | 0 of 3 | 0 of 3 |
| ring-on-tilted-post | 1 of 3 | 1 of 3 | 0 of 3 |
| spring-on-rod | 3 of 3 | 2 of 3 | 2 of 3 |
| cup-and-handle | 0 of 3 | 0 of 3 | 2 of 3 |
| three-balls | 2 of 3 | 2 of 3 | 2 of 3 |
| arch | 1 of 3 | 0 of 3 | 0 of 3 |
| pearl-in-shell | 1 of 3 | 2 of 3 | 1 of 3 |
| stair-rail | 0 of 3 | 0 of 3 | 1 of 3 |
| ringed-planet | 0 of 3 | 0 of 3 | 0 of 3 |
| table-and-stool | 2 of 3 | 1 of 3 | 2 of 3 |
| chain-links | 0 of 3 | 0 of 3 | 0 of 3 |
| nest-in-tree | 0 of 3 | 0 of 3 | 0 of 3 |
| ball-on-slope | 0 of 3 | 0 of 3 | 0 of 3 |
| molecule | 0 of 3 | 0 of 3 | 0 of 3 |
| boat-under-bridge | 0 of 3 | 0 of 3 | 0 of 3 |
| cable-around-pipes | 1 of 3 | 0 of 3 | 0 of 3 |

| What came of each program | no claims | true or false only | full feedback |
|---|---|---|---|
| built | 213 | 197 | 173 |
| refused | 8 | 15 | 8 |
| unnamed | 0 | 3 | 3 |

| Danube said | checker: true | checker: false |
|---|---|---|
| true | 3065 | 0 |
| false | 0 | 1504 |
| can't tell | 370 | 34 |

## What limits this result

- **The guide does not mention `attach`.** That is Danube's word for joining one thing to another. Without it the model had to work out touching positions by hand, and many tasks are about touching. The benchmark therefore tests feedback without the tool meant for that work. This was noticed after the rules were fixed, so it was left as it was.
- **7 of the 16 tasks were never solved in any condition:** ladder, ringed-planet, chain-links, nest-in-tree, ball-on-slope, molecule and boat-under-bridge. They cannot show a difference.
- **About 100 replies in each condition were cut off at the thinking limit.** The model then had to write its program from unfinished working.
- One small local model, used on tasks written by the makers of Danube. The other limits are in [the rules](../README.md#limits).

## The raw outputs

`2026-12-28-qwen3.5-9b.jsonl.gz` holds every reply, all the working and every verdict, failures included. To score it again:

```
gunzip -k bench/results/2026-12-28-qwen3.5-9b.jsonl.gz
python3 -m bench.score bench/results/2026-12-28-qwen3.5-9b.jsonl
```

The rules, tasks and scorer are the ones from commit `01b31ca`, made before the first run.
