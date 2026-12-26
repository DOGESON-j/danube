import hashlib
import struct
import numpy as np


def array(h, x):
    x = np.ascontiguousarray(x)
    h.update(f'{x.dtype.str}{x.shape}'.encode())
    h.update(x.tobytes())


def fingerprint(meshes):
    h = hashlib.sha256()
    for name, (v, f, *more) in meshes.items():
        h.update(struct.pack('<Q', len(name.encode())) + name.encode())
        array(h, np.asarray(v))
        h.update(struct.pack('<Q', len(f)))
        for q in f:
            h.update(struct.pack(f'<I{len(q)}q', len(q), *map(int, q)))
        for key, x in (more[0] if more else {}).items():
            h.update(struct.pack('<Q', len(key.encode())) + key.encode())
            array(h, np.asarray(x))
    return h.hexdigest()
