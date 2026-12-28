# The Danube language, version 0.1

This document says what a Danube program means. Where it and the implementation disagree, that is a bug; please report it.

## 1. Programs

A Danube file is UTF-8 text ending in `.danube`. Its grammar is a subset of Python's, so it can be read, highlighted and parsed by Python tools. It is not Python: there are no imports, classes, files or access to the machine.

**Statements:** assignment to names (including several at once, and `+=` and its relatives), expressions, `for`, `while`, `if`, `def`, `return`, `break`, `continue`, `pass`.

**Expressions:** numbers, words in quotes, `True`, `False`, `None`, lists, tuples, tables (`{}`), arithmetic (`+ - * / // % **`), comparison (`< <= > >= == !=`), `and`, `or`, `not`, `a if test else b`, `lambda`, list comprehensions, indexing, slices without a step, `*` to spread a list, calls, and `.name`.

Everything else in Python is refused. A name that is already a Danube word cannot be reused.

### Mistakes

A program with a mistake makes nothing. The whole text is read before any of it runs, so every mistake that can be seen without running is reported at once. A mistake that only running can show is reported when it is met, and ends the run.

A mistake has a **kind**, a text, and the exact part of the program it is about: line, column, end line, end column and that piece of text. Lines and columns count from 1, and columns count characters. The end is the place just after the last character. When it applies, a mistake also has the `setting`, what was `wanted`, what it `got`, known names `near` it, the `file`, and the `trail` of calls that led there.

| Kind | Means |
|---|---|
| `unreadable` | the text does not follow the grammar |
| `not-danube` | it is Python, but not Danube |
| `misplaced` | `return`, `break` or `continue` in the wrong place |
| `unknown-name`, `unknown-word`, `unknown-setting` | nothing has that name |
| `taken-name` | the name is already a Danube word |
| `missing-setting`, `too-many-settings`, `given-twice` | a call does not fit what it calls |
| `wrong-value`, `out-of-range` | a value of the wrong sort, or a place that does not exist |
| `impossible` | the shape or number asked for cannot exist |
| `no-effect` | a word would have changed nothing |
| `limit` | the run passed a limit; see section 10 |
| `refused` | any other rule; the text says which |

## 2. Space

Coordinates are `(x, y, z)`, right-handed, with z up. `front` is +y and `right` is +x. Angles given to words are in degrees; angles given to `sin`, `cos` and `tan` are in radians.

Numbers have no unit. The defaults were chosen with millimetres in mind; see section 9.

## 3. Things

A **thing** is a mesh, or a group of things. Making one adds it to the result. A thing takes the name it is first assigned to.

A `def` that makes things gives back a group holding all of them, unless it returns something else. Parts are reached by name (`car.wheel`), by index from 0 (`row[0]`) or by count from 1 (`row.item(1)`).

Giving a thing a second name does not copy it. After `b = a`, moving `b` moves `a`, because both names mean the same thing. `copy()` makes a separate one.

A thing that is attached to another moves with it. A thing that is removed cannot be used again.

### Places

A **place** is a point on a thing with a direction. Every thing has `top`, `bottom`, `left`, `right`, `front`, `back` and `center`, taken from its bounding box. A sweep also has `start` and `end`. `mark` adds more. A place has `.at` and `.facing`.

## 4. Words that make things

| Word | Makes |
|---|---|
| `sweep(path, outline or radius, error, step, ring, scale, twist, smooth, closed)` | an outline carried along a path. Unless it is a ring or open, its ends are filled inside the outline, which may have notches but may not cross itself |
| `lathe(profile, sides, error, step)` | a profile of `(distance, height)` points turned around z |
| `surface(form, u, v, error, step, ring, thickness)` | a formula of two numbers, or a skin through a list of curves |
| `solid(inside, low, high, cell, error)` | the region where a formula of `x, y, z` is below zero |
| `mesh(points, faces, kind, ...)` | exactly these points and faces, with optional numbers for every point |
| `group(...)` | a thing made of other things |
| `scatter(thing, along or over, count, ...)` | many copies, or many results of a rule, along a sweep or over a surface |
| `use(file)` | another Danube file from the same folder |

`mesh` is always available. Whatever the other words cannot say can be said point by point.

## 5. Words that act on things

| Word | Does |
|---|---|
| `move(by, turn, axis, about)` | moves and turns |
| `scale(by, about)` | resizes |
| `mirror(axis, at)` | makes a mirrored copy |
| `copy()` | makes a copy |
| `remove()` | takes the thing out of the result |
| `push(at, size, amount, toward, edge, rough)` | moves the surface near a point or a line |
| `swell(by)` | moves every point along its normal |
| `warp(rule)` | moves every point by a formula |
| `cut(rule, fill)` | keeps the side where the rule is below zero |
| `smooth(times, crease)` | subdivides |
| `thicken(by)` | gives a sheet a thickness |
| `press(hits, thick, free, link, steps, carry)` | presses a tool into sheet metal |
| `mark(name, at, facing, up)` | adds a place |
| `attach(to, by, turn, gap, sink)` | joins the thing to a place |
| `detach()` | undoes `attach` |
| `free()` | says the thing is meant to be loose, so inspection does not report it as unattached |

These act on all chosen parts when used on several (`row.items(2, 4).move(...)`).

A word that would change nothing is refused, because the writer believed it would do something.

`scatter` and `push` do not fill in values that shape the result:

- `push` needs `edge`, from just above 0 (steep) to 1 (soft).
- `scatter` needs `sink`. Along a sweep it also needs `turn` and `angle`.
- `scatter` needs `seed` whenever chance is involved: over a surface, with `wobble`, or with a range for `size`.
- `scatter` needs `within` when `toward` is given.

## 6. Words that measure

`box()` gives the low and high corners, `volume()` the volume, `points()` and `faces()` the raw mesh. `item(n)` and `items(first, last)` choose parts.

## 7. Words for numbers

- Shapes of points: `circle`, `curve`.
- Vectors: `add`, `times`, `dot`, `cross`, `length`, `unit`.
- Working with rules: `slope`, `solve`, `area`.
- Variation: `vary(low, high, seed...)`, `noise(x, y, z, size)`. Both always give the same answer for the same input. There is no unseeded randomness.
- Blending: `mix`, `clamp`, `where`.
- Ordinary functions: `sin`, `cos`, `tan`, `asin`, `acos`, `atan2`, `sinh`, `cosh`, `tanh`, `exp`, `log`, `sqrt`, `hypot`, `floor`, `ceil`, `round`, `sign`, `abs`, `min`, `max`, `radians`, `degrees`, and the number `pi`. `hypot` takes two or more values.
- Lists: `len`, `sum`, `sorted`, `reversed`, `range`, `zip`, `enumerate`, `list`, `tuple`, `int`, `float`.

## 8. Claims

```python danube
shelf = sweep([(0, 0, 0), (0, 0, 20)], outline=[(-300, -100), (300, -100), (300, 100), (-300, 100)], smooth=False)
ball = surface(lambda u, v: (50*cos(u)*sin(v), 50*sin(u)*sin(v), 75 + 50*cos(v)), u=(0, 2*pi), v=(0, pi))
claim(ball, "apart", shelf, by=4)
claim(shelf, "spans", axis="x", low=590, high=610)
```

`claim(thing, relation, other, limits)` states something about the result.

| Relation | Is true when |
|---|---|
| `"touches"`, `within=d` | the nearest distance between the surfaces is at most `d` |
| `"apart"`, `by=d` | the nearest distance between the surfaces is at least `d` |
| `"inside"` | the thing lies wholly within the other, which must be one closed mesh |
| `"spans"`, `axis`, `low`, `high` | the thing's size along the axis lies between the limits; either may be left out |

Rules:

1. **A claim never changes the result.** Removing every claim leaves the same fingerprint.
2. **Claims are about the finished result,** wherever they are written.
3. **There are three answers.** `true` and `false` are given only when the measurement settles it beyond the possible error. Otherwise the answer is `can't tell`, which is not a pass.
4. **Distance is between surfaces.** A small thing floating inside a hollow one is apart from it.
5. **The error is stated.** Every mesh carries how far its surface may lie from the shape that was written, and words that change a mesh change that number too. A claim uses the loosest mesh on each side of it, plus a small allowance for rounding. A coarse part that a claim does not mention has no effect on it.
6. **An answer says what would settle it.** It gives the size measured, the possible error, the two points measured between, and, when a limit is missed, the `change` in that size which would meet it: more than zero to grow, less than zero to shrink. For `can't tell` it names the part and line that add most of the error. `inside` gives no `change`.

What the error does not cover: the error is worked out by comparing the mesh with its formula at the middle of every edge and triangle, so a detail much smaller than the mesh can be missed. After `press` it counts only the mesh that went in, because `press` is a simulation. Places read from a mesh, such as `cup.top`, are places on the mesh as built. If a formula cannot be measured safely, the error has no limit and the answer is `can't tell`.

When a thing is compared with the thing it is attached to, the attached part is left out of the holder.

### Reports

`danube report`, or `examine(text)` in Python, gives one JSON value. A mistake in a program is part of the report, never an exception.

| Field | Holds |
|---|---|
| `result` | `refused`, `false`, `can't tell`, `true` or `no claims`; the worst answer wins |
| `faults` | only when refused: each mistake with its kind, text, line and, where known, column, source and near names |
| `claims` | each answer, as in rule 6 |
| `notes` | what the language noticed while building |
| `parts` | each mesh: `name`, `line`, `low`, `high`, `points`, `faces`, `closed`, `error`, `mark` |
| `since` | only when compared with an older report: how many parts are the `same`, and the names `changed`, `new` and `gone`; `parts` then holds only the changed and new ones |
| `left_out` | only when the whole report went to a file: how many parts were not printed |

Numbers are rounded to 6 digits. `mark` is not rounded: it comes from the exact points, faces and place of the part, and has the same limits as a fingerprint. An `error` of `null` has no limit. A report holds facts about shape. It does not say whether a thing looks right.

## 9. Sameness

The same program, folder, limits and detail give the same names, points, faces and order, bit for bit, on the same machine with the same version of numpy. Danube does not yet promise identical bits across different machines or numpy versions, because the underlying floating-point functions differ.

`danube mark` prints a fingerprint of everything in the result, in order.

## 10. Limits

A run stops with a message when it passes a limit on steps, points, nesting, list length or number of things. The limits, and `detail`, are given by the caller, not by the program.

## 11. Known weaknesses

These are choices we do not think are right yet. They are listed so nobody mistakes them for principles.

- **A default error of 0.1** suits millimetres and nothing else.
- **`press` knows about steel.** It does not belong in the core.
- **Limits and detail live outside the program,** so the text alone does not fully fix the result.
- **`sweep` with `radius` and `closed=False`** leaves a slot whose width depends on `error`, so there `error` changes the shape and not only how closely it is followed.
- **Four relations** are far too few to describe space.
- **Shape only.** There is no colour, material, light, camera or time.
