# Danube

A small language for describing things in space, building them exactly, and checking whether what you said about them is true.

Danube is made for language models to write and for people to read. A program is plain text. Running it gives a mesh, and an answer to every claim the program makes about that mesh.

![A rubber plant in a pot, built by examples/plant.danube](docs/plant.png)

```python danube
table = sweep([(0, 0, 700), (0, 0, 730)], outline=[(-600, -350), (600, -350), (600, 350), (-600, 350)], smooth=False)
table.mark("top", (0, 0, 730))
cup = lathe([(0, 0), (35, 0), (40, 90), (36, 90), (31, 6), (0, 6)])
cup.attach(table.top)
pencil = sweep([(8, 0, 740), (22, 0, 900)], radius=3.5)

claim(cup, "touches", table, within=1)
claim(cup, "spans", axis="z", low=80, high=100)
claim(pencil, "apart", cup, by=1)
```

```
$ danube check examples/claims.danube
line 7: true: table.cup touches table within 1; measured 0, give or take 0.0856
line 8: true: table.cup spans axis z low 80 high 100; measured 90, give or take 0.171
line 9: true: pencil apart table.cup by 1; measured 3.69492, give or take 0.153
```

## The ideas

1. **What is written is what is built.** Nothing is guessed, repaired or improved behind the writer's back. A program that makes no sense is refused, with the line and the reason.
2. **Say it, then check it.** A claim states what the writer believes about space. Danube measures the finished result and answers `true`, `false` or `can't tell`. A claim never changes the shape.
3. **Many ways to say a thing.** Curves, formulas, solids, single points and faces are all open to the writer. The language does not push towards one way of breaking a shape down.
4. **No subject built in.** The core should know about space, not about furniture, cars or buildings. Subjects belong in libraries written in Danube.

## Install

Danube needs Python 3.11 or newer. It is not on PyPI yet.

```
pip install git+https://github.com/DOGESON-j/danube
```

One word, `press`, also needs the Rust compiler (`rustc`). It is compiled the first time it is used.

## Use

```
danube build plant.danube -o plant.obj    build it, report on it, save it (.obj or .npz)
danube check plant.danube                 answer its claims
danube mark plant.danube                  print an exact fingerprint of the result
danube report plant.danube -o old.json    everything known about the result, as JSON
danube report plant.danube --since old.json    only what differs from an older report
```

`check` and `report` exit with 0 when every claim is true, 1 when any is false, 3 when any can't be told, and 2 when the program itself is refused.

`report` is made for a model working in a loop: write, read the report, change one thing, read what moved. It holds every mistake with its exact place, or every claim with its size, error and the change that would meet it, and every part with its line, extent and a mark that differs when the part does.

From Python:

```python
from danube import build

made = build('ball = surface(lambda u, v: (cos(u)*sin(v), sin(u)*sin(v), cos(v)), u=(0, 2*pi), v=(0, pi), error=0.001)\nclaim(ball, "spans", axis="z", low=1.9, high=2.1)')
for answer in made.claims():
    print(answer.verdict, answer.measured)
```

## Status

This is version 0.1: early, and working. The meaning of a program can still change before 1.0, and every change will be in the [changelog](CHANGELOG.md).

What is tested: programs rebuild to the same fingerprint on the same setup, planted faults are caught, distances agree with dense sampling, and broken or hostile input is refused rather than crashing.

What is **not** shown yet: that Danube, or its claims, make models better at reasoning about space. That is the reason the language exists, and measuring it is the first item on the [roadmap](ROADMAP.md).

## Read more

- [The language](spec/LANGUAGE.md)
- [Roadmap to 1.0](ROADMAP.md)
- [Related work](docs/RELATED.md)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)

Several unrelated projects also use the name Danube. The package for this one is `danube-lang`.

Licensed under [Apache 2.0](LICENSE).
