import ast
from pathlib import Path
import pytest
import danube


@pytest.mark.parametrize('path', sorted(Path(danube.__file__).parent.glob('*.py')), ids=lambda p: p.name)
def test_no_name_is_defined_twice(path):
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if isinstance(node, (ast.Module, ast.ClassDef)):
            names = [q.name for q in node.body if isinstance(q, (ast.FunctionDef, ast.ClassDef))]
            assert len(names) == len(set(names)), sorted({n for n in names if names.count(n) > 1})
