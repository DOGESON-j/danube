# Changelog

Until 1.0, any version may change what a program means. Such changes are listed under **Meaning**.

## Unreleased

**Meaning**

- `scatter` no longer fills in `turn`, `angle`, `sink`, `seed` or `within`, and `push` no longer fills in `edge`. A program that left out one that matters is now refused, with the missing names. To keep an old result, write the old values: `turn=137.5`, `angle=60`, `sink=1`, `seed=1`, `within=60`, `edge=1`.

## 0.1.0

The first public version.

- The language: sweeps, lathes, surfaces, solids, raw meshes, groups, scattering, attaching, editing.
- Claims: `touches`, `apart`, `inside` and `spans`, answered `true`, `false` or `can't tell`.
- Exact fingerprints of results.
- The `danube` command: `build`, `check` and `mark`.
