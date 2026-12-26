# Roadmap to 1.0

1.0 is a promise: a program written for it keeps its meaning. We will make that promise when the list below is done, not on a date.

## 1. Find out whether it helps

Everything else depends on this. An open benchmark, with models writing the same tasks:

- in Danube with claims, in Danube without claims, and in an established language;
- scored on whether the spatial facts asked for are true, how many attempts it took, and how many tokens;
- with the tasks, raw outputs and failures all published.

If claims do not help, they change or go.

## 2. Finish the core

- Remove the hidden defaults in `scatter` and `push`.
- Let a program state its own scale, error, limits and seed.
- Move `press` out of the core and into a library.
- A smaller core, with libraries written in Danube on top.

## 3. Say more about space

- More relations: above, facing, aligned, supported, reachable, visible from.
- Claims about many things at once ("every", "none").
- Closer error for each claim, in place of one for the whole program.
- Relations that place things, as well as relations that check them, kept clearly apart.

## 4. Exact edits

- An address for every part that survives changes elsewhere in the program.
- A way to state one change and prove nothing else moved.

## 5. More than shape

Colour, light, cameras and movement as values over space and time, not as separate systems.

## 6. A second implementation

- A stable form between the text and the mesh, so that other engines can read it.
- A shared set of test programs that any implementation can be judged by.
- A faster kernel.
- The same bits on every machine, or a clear statement of how far they may differ.

## 1.0

- The specification is complete and has no known disagreement with the implementation.
- The known weaknesses in the specification are gone, or are accepted on purpose.
- The benchmark is published.
