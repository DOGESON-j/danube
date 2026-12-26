# Related work

Danube is one attempt among many, and most of its parts have been tried before. This is a starting list, not a full survey. Corrections are welcome.

**Languages for making shapes with code.** [OpenSCAD](https://openscad.org) and [CadQuery](https://github.com/CadQuery/cadquery) are mature, widely used and far better known to today's models. If you need a CAD part, start there.

**Languages made for models.**

- [AIDL](https://arxiv.org/abs/2502.09819) gives the model a language of parts and constraints, and hands the spatial work to a geometric solver. Danube does not solve: the writer places things, and claims report whether the placement did what was meant.
- [SpatialGrammar](https://arxiv.org/abs/2604.27555) places objects in indoor scenes on a grid and has a compiler that checks constraints.
- [HDSL](https://arxiv.org/abs/2606.09738) describes indoor scenes as a tree of rooms and objects, with checking and repair of the layout.
- [Procedural Scene Programs](https://arxiv.org/abs/2510.16147) argues for ordinary step-by-step programs over purely declarative ones, with automatic correction of errors.
- [Scenethesis](https://arxiv.org/abs/2507.18625) pairs a scene language with a language of spatial constraints.

**What Danube tries to combine:** one language for both fine shape and arrangement, no built-in subject, claims that never alter the result, and an explicit `can't tell`. We have not shown that this combination is better.
