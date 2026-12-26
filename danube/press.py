import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from .shapes import Impossible

SOURCE = Path(__file__).with_name('press.rs')
YIELD = 0.00125


def program():
    store = Path(os.environ.get('DANUBE_CACHE') or Path.home() / '.cache' / 'danube')
    return store / f'press-{hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]}'


def ready():
    made = program()
    if made.exists():
        return made
    if shutil.which('rustc') is None:
        raise Impossible('press needs the Rust compiler; install it from rustup.rs')
    made.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=made.parent) as room:
        fresh = Path(room) / 'press'
        subprocess.run(['rustc', '--edition', '2021', '-C', 'opt-level=3', '-o', fresh, SOURCE], check=True, capture_output=True)
        os.replace(fresh, made)
    return made


def split(faces):
    tris, across = [], []
    for q in faces:
        tris += [(q[0], q[k], q[k + 1]) for k in range(1, len(q) - 1)]
        if len(q) == 4:
            across.append((q[1], q[3]))
    return np.array(tris, np.uint32).reshape(-1, 3), np.array(across, np.uint32).reshape(-1, 2)


def pairs(v, sheet, reach):
    cells = {}
    key = np.floor(v / reach).astype(int)
    for i, k in enumerate(map(tuple, key)):
        cells.setdefault(k, []).append(i)
    around = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)]
    found = {}
    for k, mine in cells.items():
        near = np.array([i for a in around for i in cells.get((k[0] + a[0], k[1] + a[1], k[2] + a[2]), [])])
        if (sheet[near] == sheet[near[0]]).all():
            continue
        for i in mine:
            other = near[sheet[near] != sheet[i]]
            if len(other):
                d = np.linalg.norm(v[other] - v[i], axis=1)
                j = int(np.argmin(d))
                if d[j] < reach:
                    a, b = sorted((i, int(other[j])))
                    found[a, b] = float(d[j])
    return found


def press(sheets, hits, thick, free, link, steps):
    solver = ready()
    sizes = [len(v) for v, _ in sheets]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    v = np.vstack([p for p, _ in sheets])
    sheet = np.repeat(np.arange(len(sheets)), sizes)
    parts = [split(f) for _, f in sheets]
    tris = np.vstack([t + s for (t, _), s in zip(parts, starts)])
    across = np.vstack([a + s for (_, a), s in zip(parts, starts)])
    ties = pairs(v, sheet, link) if link else {}
    data = [np.array([len(v), len(tris), len(across), len(ties), len(hits), len(sheets), steps], '<u4').tobytes(), np.array([YIELD], '<f4').tobytes(), np.asarray(starts[:-1], '<u4').tobytes()]
    data += [np.asarray(k, '<f4').tobytes() for k in (v, thick, free)] + [np.asarray(k, '<u4').tobytes() for k in (tris, across)]
    for (a, b), far in ties.items():
        data += [np.array([a, b], '<u4').tobytes(), np.array([far * .6, max(link, far)], '<f4').tobytes()]
    for line, by, radius in hits:
        data += [np.array([len(line)], '<u4').tobytes(), np.array([radius, *by], '<f4').tobytes(), np.asarray(line, '<f4').tobytes()]
    out = np.frombuffer(subprocess.run([solver], input=b''.join(data), stdout=subprocess.PIPE, check=True).stdout, '<f4')
    new, bent, still = out[:3 * len(v)].reshape(-1, 3).astype(float), out[3 * len(v):-1].astype(float), float(out[-1])
    ends = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]]])
    before = np.linalg.norm(v[ends[:, 0]] - v[ends[:, 1]], axis=1)
    after = np.linalg.norm(new[ends[:, 0]] - new[ends[:, 1]], axis=1)
    stretch = np.abs(after / np.maximum(before, 1e-9) - 1)
    facts = {'moved': float(np.linalg.norm(new - v, axis=1).max()), 'stretch': float(np.average(stretch, weights=before)),
             'most': float(np.percentile(stretch, 99.9)), 'speed': still, 'ties': len(ties)}
    return [new[a:b] for a, b in zip(starts, starts[1:])], [bent[a:b] for a, b in zip(starts, starts[1:])], facts
