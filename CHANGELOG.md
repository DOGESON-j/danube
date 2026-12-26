# Changelog

Until 1.0, any version may change what a program means. Such changes are listed under **Meaning**.

## Unreleased

**Meaning**

- `scatter` no longer fills in `turn`, `angle`, `sink`, `seed` or `within`, and `push` no longer fills in `edge`. A program that left out one that matters is now refused, with the missing names. To keep an old result, write the old values: `turn=137.5`, `angle=60`, `sink=1`, `seed=1`, `within=60`, `edge=1`.
- `~x` is refused. It used to mean `+x`, silently.

**Added**

- Every mistake that can be seen without running is reported at once, each with its kind, exact place and source text. In Python they are `DanubeError.faults`.

**Changed**

- No message is worded by Python any more.

## 0.1.0

The first public version.

- The language: sweeps, lathes, surfaces, solids, raw meshes, groups, scattering, attaching, editing.
- Claims: `touches`, `apart`, `inside` and `spans`, answered `true`, `false` or `can't tell`.
- Exact fingerprints of results.
- The `danube` command: `build`, `check` and `mark`.
