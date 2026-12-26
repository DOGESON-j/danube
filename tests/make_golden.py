import json
import platform
from pathlib import Path
import numpy as np
from danube import build, fingerprint

HERE = Path(__file__).parent
programs = {}
for path in sorted((HERE.parent / 'examples').glob('*.danube')):
    meshes = build(path.read_text(), path.parent).meshes()
    points = np.concatenate([m[0] for m in meshes.values()])
    programs[path.name] = {'fingerprint': fingerprint(meshes), 'points': len(points), 'faces': sum(len(m[1]) for m in meshes.values()),
                           'low': points.min(0).tolist(), 'high': points.max(0).tolist()}
made_on = {'system': platform.system(), 'machine': platform.machine(), 'numpy': np.__version__}
(HERE / 'golden.json').write_text(json.dumps({'made_on': made_on, 'programs': programs}, indent=1) + '\n')
