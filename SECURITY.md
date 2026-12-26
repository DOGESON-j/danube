# Security

Danube reads a program with its own interpreter. It does not run it as Python, gives it no access to the machine, and lets `use` read only `.danube` files and other text inside the program's own folder. Steps, points, nesting and list lengths are limited.

That is protection against accidents. **It has not been audited as a sandbox.** If you run programs from people or models you do not trust, run Danube in an isolated process with its own limits on time and memory.

`press` compiles a small Rust program that ships with Danube and keeps it in `~/.cache/danube`, or in the folder named by `DANUBE_CACHE`.

To report a problem privately, use "Report a vulnerability" under the Security tab of the repository.
