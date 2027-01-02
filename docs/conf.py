"""Sphinx configuration of the vegam documentation.

Build (from the root of the repository, with vegam installed: uv pip install .)::

    uv pip install -r docs/requirements.txt
    sphinx-build -b html docs docs/_build/html

Before reading the sources, this runs doxygen (C++ reference, rendered by
Breathe) and docs/viz/generate.py, which computes with vegam the data of the
animated diagrams.
"""

import enum
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.util import inspect as sphinx_inspect
from sphinx.util import logging

logger = logging.getLogger(__name__)

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent

project = "vegam"
author = "Chenna Kautilya"
copyright = "2026, Chenna Kautilya"
release = (ROOT / "VERSION").read_text().strip()
version = release

# docs/_ext/api_sync.py checks that the API reference is in sync with the code.
sys.path.insert(0, str(DOCS / "_ext"))

extensions = [
    "api_sync",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "myst_parser",
    "breathe",
    "sphinx_copybutton",
    "sphinxext.opengraph",
    "sphinx_sitemap",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "_doxygen", "_generated", "README.md", "viz", "worker"]
templates_path = ["_templates"]

myst_enable_extensions = ["colon_fence", "dollarmath", "deflist", "attrs_inline", "attrs_block"]
myst_heading_anchors = 3
REPO_URL = "https://github.com/hashb/vegam"

# Python reference. The extension's functions carry their signature on the
# first line of their docstring (nanobind), which autodoc reads.
autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_docstring_signature = True
autodoc_default_options = {"members": True, "undoc-members": True}
add_module_names = False
python_use_unqualified_type_names = True
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}
nitpicky = False

# C++ reference.
breathe_projects = {"vegam": str(DOCS / "_doxygen" / "xml")}
breathe_default_project = "vegam"
breathe_default_members = ("members",)
breathe_show_include = True
cpp_index_common_prefix = ["vegam::", "vegam::constraint::", "vegam::algorithm::", "vegam::parameterizer::"]

docs_version = os.environ.get("VEGAM_DOCS_VERSION", "").strip()
docs_git_ref = os.environ.get("VEGAM_DOCS_GIT_REF", "").strip() or (
    "main" if docs_version in ("", "latest") else docs_version
)

html_theme = "furo"
html_title = f"vegam {release} (dev)" if docs_version == "latest" else f"vegam {release}"
html_favicon = "_static/favicon.svg"
html_context = {"vegam_docs_version": docs_version or f"v{release}"}
html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/version-switcher.html",
        "sidebar/search.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/ethical-ads.html",
        "sidebar/scroll-end.html",
        "sidebar/variant-selector.html",
    ]
}

# Search and link previews: canonical URLs and sitemap.xml (html_baseurl),
# and Open Graph and Twitter card tags with a meta description per page.
# Release builds emit canonical /stable/ URLs; dev builds point to /latest/
# (blocked from indexing by robots.txt and X-Robots-Tag).
html_baseurl = "https://docs.vegam.fyi/latest/" if docs_version == "latest" else "https://docs.vegam.fyi/stable/"
sitemap_url_scheme = "{link}"
ogp_site_url = html_baseurl
ogp_site_name = "vegam"
ogp_image = "_static/og.png"
ogp_image_alt = (
    "The vegam logo above the words: Time-optimal path parameterization for robots. Fast. Smooth. Extensible."
)
ogp_social_cards = {"enable": False}
ogp_custom_meta_tags = ['<meta name="twitter:card" content="summary_large_image">']
# _generated/static/viz-data is written by docs/viz/generate.py at builder-inited.
(DOCS / "_generated" / "static").mkdir(parents=True, exist_ok=True)
html_static_path = ["_static", "_generated/static"]
html_extra_path = ["llms.txt"]  # https://llmstxt.org, an index of these pages for AI tools
html_css_files = ["viz/vegam-viz.css", "version-switcher.css"]
html_js_files = ["viz/vegam-viz.js", "version-switcher.js"]
html_theme_options = {
    "source_repository": REPO_URL,
    "source_branch": docs_git_ref,
    "source_directory": "docs/",
    "light_logo": "vegam-logo.svg",
    "dark_logo": "vegam-logo-dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {"color-brand-primary": "#1f5fbf", "color-brand-content": "#1f5fbf"},
    "dark_css_variables": {"color-brand-primary": "#7fb0ff", "color-brand-content": "#7fb0ff"},
}
pygments_style = "friendly"
pygments_dark_style = "monokai"


def _run_doxygen(app):
    doxygen = shutil.which("doxygen")
    if doxygen is None:
        raise RuntimeError("doxygen is needed for the C++ reference (apt install doxygen, brew install doxygen)")
    subprocess.run([doxygen, "Doxyfile"], cwd=DOCS, check=True)
    _drop_overridden_using_members(DOCS / "_doxygen" / "xml")


def _drop_overridden_using_members(xml_dir):
    # Doxygen bug: `using Base::f;` in a class that also overrides a virtual
    # `f` adds that base `f` to the class next to the override, and Breathe
    # then reports a duplicate C++ declaration. The copy keeps its base class
    # in its definition ("void vegam::LinearConstraint::f"): drop it when the
    # class has its own override of the same base member.
    for path in xml_dir.glob("class*.xml"):
        tree = ET.parse(path)
        changed = False
        for compound in tree.iter("compounddef"):
            prefix = compound.findtext("compoundname", "") + "::"

            def own(member, prefix=prefix):
                return member.findtext("definition", "").rsplit(" ", 1)[-1].startswith(prefix)

            overridden = {
                reimplements.get("refid")
                for m in compound.iter("memberdef")
                if (reimplements := m.find("reimplements")) is not None and own(m)
            }
            for section in compound.iter("sectiondef"):
                for member in list(section.findall("memberdef")):
                    base = member.find("reimplements")
                    if base is not None and base.get("refid") in overridden and not own(member):
                        section.remove(member)
                        changed = True
        if changed:
            tree.write(path, encoding="UTF-8", xml_declaration=True)


def _generate_viz_data(app):
    # The data of the animations, computed with the installed vegam.
    if os.environ.get("VEGAM_DOCS_SKIP_VIZ") == "1" and (DOCS / "_generated" / "static" / "viz-data").exists():
        return
    subprocess.run([sys.executable, str(DOCS / "viz" / "generate.py"), str(DOCS / "_generated" / "static")], check=True)


_NB_GETTER = re.compile(r"^\(self\) -> (.+)$")


def _short_type(name):
    name = name.replace("vegam._vegam.", "").replace("collections.abc.", "")
    return name.replace("numpy.typing.NDArray[numpy.float64]", "ndarray")


def _nanobind_property_docstring(app, what, name, obj, options, lines):
    # A property bound with nanobind has the signature of its getter as its
    # docstring ("(self) -> float", then the documentation, if any): show
    # the documentation and the type.
    fget = getattr(obj, "fget", None)
    doc = getattr(fget, "__doc__", None) or ""
    first = doc.split("\n", 1)[0]
    match = _NB_GETTER.match(first)
    if not match:
        return
    rest = doc.split("\n", 1)[1].strip() if "\n" in doc else ""
    writable = getattr(obj, "fset", None) is not None
    kind = f"``{_short_type(match.group(1))}``{'' if writable else ', read-only'}"
    lines[:] = [f"{rest} ({kind})" if rest else f"({kind})"]


def _short_signature(app, what, name, obj, options, signature, return_annotation):
    if what == "class" and isinstance(obj, enum.EnumMeta):
        # An enum is not constructed by its users: show no "(*values)".
        return ("", None)
    if signature is None and return_annotation is None:
        return None
    return (
        _short_type(signature) if signature else signature,
        _short_type(return_annotation) if return_annotation else return_annotation,
    )


def _is_nanobind(obj):
    return type(obj).__module__ == "nanobind"


# Autodoc only documents routines as methods: a static method bound with
# nanobind is an nb_func, which is not one, and would be listed as an
# attribute ("cubic_spline = <nanobind.nb_func object>") with neither its
# signature nor its documentation.
_isroutine = sphinx_inspect.isroutine
_isstaticmethod = sphinx_inspect.isstaticmethod
sphinx_inspect.isroutine = lambda obj: _isroutine(obj) or type(obj).__name__ == "nb_func"


def _nb_isstaticmethod(obj, cls=None, name=None):
    if cls is not None and name is not None:
        for base in getattr(cls, "__mro__", ()):
            if name in base.__dict__:
                if type(base.__dict__[name]).__name__ == "nb_func":
                    return True
                break
    return _isstaticmethod(obj, cls=cls, name=name)


sphinx_inspect.isstaticmethod = _nb_isstaticmethod


def _nanobind_classes(module):
    seen = set()
    stack = [module]
    while stack:
        owner = stack.pop()
        for value in vars(owner).values():
            if isinstance(value, type) and _is_nanobind(value) and id(value) not in seen:
                seen.add(id(value))
                stack.append(value)
                yield value


def _nanobind_constructor_signatures(app):
    # The constructor of a class bound with nanobind takes (*args, **kwargs)
    # as far as inspect can tell; its signatures are on the first lines of
    # the docstring of __init__ ("__init__(self, a: int = 0) -> None", one
    # line per overload). Autodoc reads the signatures of a class on the
    # first lines of the class docstring: move them there, with the
    # documentation of the constructor after the documentation of the class.
    import vegam._vegam

    for cls in _nanobind_classes(vegam._vegam):
        if isinstance(cls, enum.EnumMeta):
            continue
        init = cls.__dict__.get("__init__")
        overloads = getattr(init, "__nb_signature__", None)
        if not overloads:
            continue
        lines = (init.__doc__ or "").split("\n")
        signatures = []
        for line in lines[: len(overloads)]:
            match = re.match(r"__init__\(self(?:, )?(.*)\) -> None$", line)
            if match is None:
                raise RuntimeError(f"unexpected signature of {cls.__qualname__}.__init__: {line!r}")
            signatures.append(f"{cls.__name__}({_short_type(match.group(1))})")
        docs = [(cls.__doc__ or "").strip()]
        docs += [doc.strip() for _, doc, _ in overloads if doc and doc.strip() not in docs]
        cls.__doc__ = "\n".join(signatures) + "\n\n" + "\n\n".join(d for d in docs if d)


_NB_OVERLOAD = re.compile(r"^\d+\. ``\w+\((.*)\)(?: -> .*)?``$")


def _nanobind_overload_docstring(app, what, name, obj, options, lines):
    # The docstring of an overloaded nanobind function repeats every
    # signature after "Overloaded function.", which autodoc already shows
    # above: keep the documentation of each overload, with its parameters.
    if not _is_nanobind(obj) or "Overloaded function." not in lines:
        return
    body = lines[lines.index("Overloaded function.") + 1 :]
    docs = []
    for line in body:
        match = _NB_OVERLOAD.match(line)
        if match:
            params = ", ".join(
                p.split(":")[0].split("=")[0].strip()
                for p in match.group(1).split(", ")
                if p.split(":")[0].strip() not in ("self", "/", "*")
            )
            docs.append([f"``({params})``:"])
        elif docs and line.strip():
            docs[-1].append(line.strip())
    docs = [d for d in docs if len(d) > 1]
    if len({" ".join(d[1:]) for d in docs}) == 1:
        lines[:] = docs[0][1:]
    else:
        lines[:] = [line for d in docs for line in (" ".join(d), "")]


def _no_nanobind_attributes(app, what, name, obj, options, lines):
    if what == "attribute" and _is_nanobind(obj) and callable(obj):
        logger.warning(f"{name} is documented as an attribute: autodoc does not see it as a function")


def _short_signature_types(app, doctree):
    # Autodoc passes only the first signature of an overloaded nanobind
    # function through autodoc-process-signature: shorten the types of the
    # others here.
    for sig in doctree.findall(addnodes.desc_signature):
        for text in list(sig.findall(nodes.Text)):
            short = text.astext().replace("vegam._vegam.", "").replace("collections.abc.", "")
            if short != text.astext():
                text.parent.replace(text, nodes.Text(short))


def setup(app):
    app.connect("builder-inited", _run_doxygen)
    app.connect("builder-inited", _generate_viz_data)
    app.connect("builder-inited", _nanobind_constructor_signatures)
    app.connect("autodoc-process-docstring", _nanobind_property_docstring)
    app.connect("autodoc-process-docstring", _nanobind_overload_docstring)
    app.connect("autodoc-process-docstring", _no_nanobind_attributes)
    app.connect("autodoc-process-signature", _short_signature)
    app.connect("doctree-read", _short_signature_types)
