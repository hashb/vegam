"""Check that the API reference is in sync with the code.

The docs build runs these checks (docs/conf.py loads this file as a Sphinx
extension) and reports each problem as a warning, which fails the build
with ``-W``. They can also be run on their own, with vegam installed and
doxygen on the PATH::

    python docs/_ext/api_sync.py

Python (docs/api/python.rst):

- every public name of vegam, vegam.algorithm, vegam.constraint and
  vegam.parameterizer is documented;
- every argument of the compiled extension has a name (no ``arg`` or
  ``arg0``), so that the signatures in the reference can be called with
  keyword arguments;
- the documented classes of the extension, their methods and properties
  (including those inherited from another class of the extension) have a
  docstring;
- a keyword argument named in a docstring (````name=...````, or
  ````f(name=...)```` for a function of vegam) is a parameter of the
  function documented, or of ``f``.

C++ (docs/api/cpp.rst):

- every public class, struct, function, type alias, enum and variable of
  the vegam namespaces is documented (and each overload of a function);
- every class and struct is documented with ``:undoc-members:``, so that
  members without a documentation comment still show their signature.
"""

import importlib
import inspect
import re
import shutil
import subprocess
import sys
import tempfile
import types
import xml.etree.ElementTree as ET
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent

PYTHON_MODULES = ["vegam", "vegam.algorithm", "vegam.constraint", "vegam.parameterizer"]
CPP_NAMESPACES = ["vegam", "vegam::algorithm", "vegam::constraint", "vegam::parameterizer"]

_AUTO_DIRECTIVE = re.compile(r"^\.\. (auto\w+|py:\w+|data)::\s+(\S+)", re.M)
_DOXYGEN_DIRECTIVE = re.compile(r"^\.\. doxygen(\w+)::\s+(.+?)\s*$", re.M)
_UNNAMED_ARG = re.compile(r"[(,]\s*(arg\d*)\s*:")
_BACKTICKS = re.compile(r"``(.+?)``|`([^`]+)`")
_KWARG = re.compile(r"(?<![\w.])(\w+)=(?!=)")
_CALL = re.compile(r"(?<![\w.])([A-Za-z_][\w.]*)\((.*)\)")


# ---------------------------------------------------------------- Python


def _is_nanobind(obj):
    """Whether obj is a class or function of the compiled extension (not a Python subclass)."""
    if inspect.isclass(obj):
        return obj.__module__ == "vegam._vegam"
    return type(obj).__module__ == "nanobind"


def _resolve(target):
    """Import the object a dotted name refers to (None when it does not exist)."""
    parts = target.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for part in parts[i:]:
                obj = getattr(obj, part)
        except AttributeError:
            return None
        return obj
    return None


def _documented_python(rst):
    """Objects documented in python.rst, and the modules documented with :members:."""
    objects = []
    modules = set()
    for match in _AUTO_DIRECTIVE.finditer(rst):
        directive, target = match.groups()
        obj = _resolve(target)
        if obj is None:
            continue
        options = rst[match.end() :].split("\n\n", 1)[0]
        if directive == "automodule":
            if ":members:" in options:
                modules.add(target)
            continue
        objects.append((target, obj, options))
    return objects, modules


def _signatures(obj):
    """Signatures of a callable as (text, parameter names), one per overload."""
    overloads = getattr(obj, "__nb_signature__", None)
    if overloads:
        result = []
        for sig, _, _ in overloads:
            params = sig[sig.index("(") + 1 : sig.rindex(")")]
            names = {p.split(":")[0].split("=")[0].strip().lstrip("*") for p in _split_params(params)}
            result.append((sig, names - {"self", "/", ""}))
        return result
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return []
    return [(str(signature), set(signature.parameters) - {"self"})]


def _split_params(params):
    # Split on the commas that are not inside brackets (types like dict[str, int]).
    depth, current, out = 0, "", []
    for char in params:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            out.append(current)
            current = ""
        else:
            current += char
    out.append(current)
    return out


def _callables(name, obj):
    """The documented callables of an object: itself and its methods."""
    if inspect.isclass(obj):
        init = obj.__dict__.get("__init__")
        if init is None:
            init = getattr(obj, "__init__", None)
        yield name, obj, init
        for cls in obj.__mro__:
            if cls is object or not (cls.__module__ or "").startswith("vegam"):
                continue
            for key, value in vars(cls).items():
                if key.startswith("_") and key != "__call__":
                    continue
                if isinstance(value, (staticmethod, classmethod)):
                    value = value.__func__
                if callable(value) and not inspect.isclass(value):
                    yield f"{name}.{key}", value, value
    elif callable(obj):
        yield name, obj, obj


def _doc_of(obj):
    if _is_nanobind(obj) and getattr(obj, "__nb_signature__", None):
        return "\n".join(doc for _, doc, _ in obj.__nb_signature__ if doc)
    return inspect.getdoc(obj) or ""


def _public_namespace():
    namespace = {}
    for module_name in PYTHON_MODULES:
        module = importlib.import_module(module_name)
        for name in getattr(module, "__all__", ()):
            namespace.setdefault(name, getattr(module, name))
    return namespace


def check_python(rst_path=DOCS / "api" / "python.rst"):
    problems = []
    rst = Path(rst_path).read_text()
    documented, documented_modules = _documented_python(rst)
    documented_ids = {id(obj) for _, obj, _ in documented}

    # Every public name is documented.
    for module_name in PYTHON_MODULES:
        module = importlib.import_module(module_name)
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name)
            if isinstance(obj, types.ModuleType) or module_name in documented_modules:
                continue
            if id(obj) not in documented_ids and f"{module_name}.{name}" not in rst:
                problems.append(f"{module_name}.{name} is public but not documented in {rst_path.name}")

    # The compiled extension names its arguments.
    import vegam._vegam

    stack, seen = [vegam._vegam], set()
    while stack:
        owner = stack.pop()
        for key, value in vars(owner).items():
            if id(value) in seen or (key.startswith("_") and key not in ("__init__", "__call__")):
                continue
            seen.add(id(value))
            if inspect.isclass(value) and _is_nanobind(value):
                stack.append(value)
            for sig in getattr(value, "__nb_signature__", None) or ():
                if _UNNAMED_ARG.search(sig[0]):
                    where = getattr(owner, "__qualname__", owner.__name__)
                    problems.append(f"vegam._vegam {where}.{key} has an unnamed argument: {sig[0]}")

    # The documented classes of the extension have docstrings.
    for target, obj, options in documented:
        if not inspect.isclass(obj):
            continue
        for cls in obj.__mro__:
            if not _is_nanobind(cls):
                continue
            if cls is obj or ":inherited-members:" in options:
                no_doc = not (cls.__doc__ or "").strip() or cls.__doc__ == type(cls).__doc__
                if cls is obj and no_doc:
                    problems.append(f"{target}: class {cls.__qualname__} has no docstring")
                for key, value in vars(cls).items():
                    if key.startswith("_") or inspect.isclass(value):
                        continue
                    if isinstance(value, property):
                        doc = (value.fget.__doc__ or "") if value.fget else ""
                        # nanobind: "(self) -> type" on the first line, then the docstring.
                        has_doc = bool(doc.split("\n", 1)[1].strip()) if "\n" in doc else False
                    elif callable(value):
                        has_doc = bool(_doc_of(value).strip())
                    else:
                        continue
                    if not has_doc:
                        problems.append(f"{target}: {cls.__qualname__}.{key} has no docstring")

    # Keyword arguments named in docstrings exist.
    namespace = _public_namespace()
    for target, obj, _ in documented:
        for name, doc_obj, sig_obj in _callables(target, obj):
            doc = inspect.getdoc(obj) if doc_obj is obj and inspect.isclass(obj) else _doc_of(doc_obj)
            params = set().union(*(names for _, names in _signatures(sig_obj))) if sig_obj else set()
            if not params:
                continue
            for match in _BACKTICKS.finditer(doc or ""):
                span = match.group(1) or match.group(2)
                call = _CALL.search(span)
                if call:
                    callee = _resolve(call.group(1)) or namespace.get(call.group(1).split(".")[-1])
                    if callee is None or not callable(callee):
                        continue
                    callee_params = set()
                    for _, _, callee_sig in _callables(call.group(1), callee):
                        for _, names in _signatures(callee_sig):
                            callee_params |= names
                        break
                    for kwarg in _KWARG.findall(call.group(2)):
                        if callee_params and kwarg not in callee_params:
                            problems.append(
                                f"{name}: docstring passes {kwarg}= to {call.group(1)}, which has no such parameter"
                            )
                    continue
                kwarg = re.match(r"(\w+)=(?!=)", span)
                if kwarg and kwarg.group(1) not in params:
                    problems.append(f"{name}: docstring names {kwarg.group(1)}=, which is not a parameter")
    return problems


# ------------------------------------------------------------------- C++


def _text(element):
    return "".join(element.itertext()).strip() if element is not None else ""


def _public_cpp(xml_dir):
    """Public C++ API in the Doxygen XML: {qualified name: number of declarations}."""
    api = {}
    index = ET.parse(Path(xml_dir) / "index.xml").getroot()
    for compound in index.findall("compound"):
        kind = compound.get("kind")
        name = _text(compound.find("name"))
        if "detail" in name.split("::"):
            continue
        if kind in ("class", "struct"):
            tree = ET.parse(Path(xml_dir) / f"{compound.get('refid')}.xml")
            definition = tree.find("compounddef")
            assert definition is not None, compound.get("refid")
            if definition.get("prot", "public") != "public":
                continue
            if any(name.startswith(f"{ns}::") and name.count("::") == ns.count("::") + 1 for ns in CPP_NAMESPACES):
                api[name] = 1
        elif kind == "namespace" and name in CPP_NAMESPACES:
            tree = ET.parse(Path(xml_dir) / f"{compound.get('refid')}.xml")
            for section in tree.iter("sectiondef"):
                for member in section.findall("memberdef"):
                    if member.get("kind") in ("function", "typedef", "enum", "variable"):
                        qualified = f"{name}::{_text(member.find('name'))}"
                        api[qualified] = api.get(qualified, 0) + 1
    return api


def check_cpp(xml_dir, rst_path=DOCS / "api" / "cpp.rst"):
    problems = []
    rst = Path(rst_path).read_text()
    referenced = {}
    for match in _DOXYGEN_DIRECTIVE.finditer(rst):
        directive, target = match.groups()
        name = target.split("(", 1)[0].strip()
        referenced[name] = referenced.get(name, 0) + 1
        if directive in ("class", "struct"):
            options = rst[match.end() :].split("\n\n", 1)[0]
            if ":undoc-members:" not in options:
                problems.append(f"{rst_path.name}: doxygen{directive}:: {name} needs :undoc-members:")
    for name, count in sorted(_public_cpp(xml_dir).items()):
        if name not in referenced:
            problems.append(f"{name} is public but not documented in {rst_path.name}")
        elif count > 1 and referenced[name] < count:
            problems.append(f"{name} has {count} overloads; {rst_path.name} documents {referenced[name]}")
    return problems


# ---------------------------------------------------------------- Sphinx


def _check(app):
    from sphinx.util import logging

    logger = logging.getLogger("api_sync")
    xml_dir = Path(app.config.breathe_projects[app.config.breathe_default_project])
    for problem in check_cpp(xml_dir) + check_python():
        logger.warning(problem, type="api_sync")


def setup(app):
    # After docs/conf.py has run doxygen (default priority 500).
    app.connect("builder-inited", _check, priority=900)
    return {"parallel_read_safe": True, "parallel_write_safe": True}


def main():
    doxygen = shutil.which("doxygen")
    if doxygen is None:
        sys.exit("doxygen is needed (apt install doxygen, brew install doxygen)")
    with tempfile.TemporaryDirectory() as out:
        config = (DOCS / "Doxyfile").read_text() + f"\nOUTPUT_DIRECTORY = {out}\n"
        subprocess.run([doxygen, "-"], input=config, text=True, cwd=DOCS, check=True)
        problems = check_cpp(Path(out) / "xml") + check_python()
    for problem in problems:
        print(problem)
    print(f"{len(problems)} problem(s)" if problems else "The API reference is in sync with the code.")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
