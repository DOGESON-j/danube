# Changelog

Until 1.0, any version may change what a program means. Such changes are listed under **Meaning**.

## Unreleased

**Meaning**

- `scatter` no longer fills in `turn`, `angle`, `sink`, `seed` or `within`, and `push` no longer fills in `edge`. A program that left out one that matters is now refused, with the missing names. To keep an old result, write the old values: `turn=137.5`, `angle=60`, `sink=1`, `seed=1`, `within=60`, `edge=1`.
- `~x` is refused. It used to mean `+x`, silently.
- A closed `sweep` whose outline crosses itself is refused, unless it is a ring, because its ends cannot be filled.

**Added**

- Every mistake that can be seen without running is reported at once, each with its kind, exact place and source text. In Python they are `DanubeError.faults`.
- An answer to a claim gives the two points measured between, the change that would meet a missed limit, and the part to blame when it can't tell.
- `danube report`, and `examine` and `since` in Python: one JSON report of mistakes, claims and parts, and what differs from an older one.

**Changed**

- No message is worded by Python any more.
- The possible error of a claim comes from the parts it names, not from the loosest part of the program.

**Fixed**

- `hypot(x, y, z)` measures through all its values. Inside a formula it used to leave out the third without a word. A function given the wrong number of values is refused; an extra value used to be overwritten.
- The ends of a `sweep` with a notched outline are filled only inside the outline. They used to reach across the notch, so claims measured against them could be wrong.
- A mistake inside a function from a used file is shown in that file. Before, it could crash, or show a line of the wrong file.
- Changing a mesh with `scale`, `warp`, `push`, `swell`, `thicken` or a `scatter` size now changes its possible error. Before, a coarse thing made much larger could be answered `true` or `false` when the right answer was `can't tell`.

## 0.1.0

The first public version.

- The language: sweeps, lathes, surfaces, solids, raw meshes, groups, scattering, attaching, editing.
- Claims: `touches`, `apart`, `inside` and `spans`, answered `true`, `false` or `can't tell`.
- Exact fingerprints of results.
- The `danube` command: `build`, `check` and `mark`.
