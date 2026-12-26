# Contributing

Danube is young, and the most useful thing you can bring is a program that should work and does not, or something about space that you could not say.

## Setting up

```
git clone https://github.com/DOGESON-j/danube
cd danube
pip install -e ".[test]"
pytest
```

The tests for `press` need `rustc`.

## Changing the language

Open an issue before writing code. Say:

1. what cannot be said today, with the program you wish you could write;
2. what it should mean, including when it should be refused;
3. why it belongs in the core and not in a library.

A change to the language arrives with its specification, its tests and a line in the changelog, together.

We say no to: silent repair of a program, defaults that shape the result without being stated, words for a single subject, and anything that makes a claim alter the mesh.

## Changing results

`tests/golden.json` holds fingerprints of the example programs. If your change alters them on purpose, run `PYTHONPATH=. python tests/make_golden.py` and explain the difference in the pull request.

## Style

Names carry the meaning; the code has no comments. Error messages are plain sentences that tell the writer what to do next.
