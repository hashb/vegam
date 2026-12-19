"""The installed package carries its type information (PEP 561): the
``py.typed`` marker, and the stubs of the extension generated at build time
(VEGAM_PYTHON_STUBS in CMakeLists.txt)."""

import ast
import pathlib

import vegam
import vegam._vegam as _core

_STUB = pathlib.Path(_core.__file__).with_name("_vegam.pyi")


def test_py_typed_marker():
    assert pathlib.Path(vegam.__file__).with_name("py.typed").is_file()


def test_extension_stub_covers_the_module():
    assert _STUB.is_file(), f"no type stubs next to {_core.__file__}"
    tree = ast.parse(_STUB.read_text(encoding="utf-8"), filename=str(_STUB))
    defined = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            defined.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
    public = {name for name in vars(_core) if not name.startswith("__")}
    assert public - defined == set()
