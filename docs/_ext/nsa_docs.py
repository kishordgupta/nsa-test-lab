"""Project-specific Sphinx behaviour.

- Detector docstrings list only their own parameters and attributes. The API
  pages add the inherited ones, so each page is complete.
- Every detector page states its family, fidelity and source.
- A class name in backticks links to its API page, in every document.
"""

import inspect
import re

from docutils import nodes
from sphinx import addnodes

import nsa_test_lab
from nsa_test_lab import models
from nsa_test_lab.factory import MODEL_INFO

# Sentences that send readers to a base class; the merged page needs none.
_POINTER = re.compile(
    r"^(?:See :class:`[^`]+` for (?:the )?(?:others|other parameters|"
    r"parameters)\.|Other parameters are[^\n]*(?:\n[^\n]+)*)\n?", re.M)
_SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}\n", re.M)

TARGETS = {name: f"nsa_test_lab.{name}" for name in MODEL_INFO}
TARGETS["BaseDetector"] = "nsa_test_lab.BaseDetector"
TARGETS.update({name: f"nsa_test_lab.models.{name}"
                for name in ("BaseNSA", "BaseSphereNSA")})
TARGETS.update({name: f"nsa_test_lab.{name}"
                for name in ("build_model", "model_info", "model_names")})
TARGETS.update({name: f"nsa_test_lab.utils.{name}" for name in (
    "SelfSpace", "estimate_coverage", "evaluate", "generate_data")})


def split_sections(doc):
    """Split a numpydoc string into ``[(title, body), ...]``."""
    parts = _SECTION.split(doc)
    return [("", parts[0])] + list(zip(parts[1::2], parts[2::2]))


def entries(body):
    """Map each name in a parameter list to the text that describes it.

    ``a, b : int`` is stored under both names.
    """
    found = {}
    for block in re.split(r"\n(?=\S)", body.strip("\n")):
        head = block.split("\n", 1)[0].split(" :", 1)[0]
        if re.fullmatch(r"[\w*, ]+", head):
            for name in head.split(", "):
                found[name] = block.rstrip()
    return found


def class_entries(cls, title):
    """Entries of section ``title``, where subclasses override bases."""
    merged = {}
    for base in reversed(cls.__mro__):
        if base.__module__.startswith("nsa_test_lab"):
            doc = _POINTER.sub("", inspect.cleandoc(base.__doc__ or ""))
            merged.update(entries(dict(split_sections(doc)).get(title, "")))
    return merged


def complete_docstring(cls):
    """Return the docstring of ``cls`` with inherited entries filled in."""
    doc = _POINTER.sub("", inspect.cleandoc(cls.__doc__ or ""))
    sections = split_sections(doc)
    own = dict(sections)
    signature = [p for p in inspect.signature(cls.__init__).parameters
                 if p != "self"]
    known = class_entries(cls, "Parameters")
    parameters = [known[name] for name in signature if name in known]
    attributes = class_entries(cls, "Attributes").values()

    text = [own[""].strip()]
    if cls.__name__ in MODEL_INFO:
        text.append(_facts(MODEL_INFO[cls.__name__]))
    # A block that covers several names must appear only once.
    if parameters:
        text.append("Parameters\n----------\n"
                    + "\n".join(dict.fromkeys(parameters)))
    if attributes:
        text.append("Fitted attributes\n-----------------\n"
                    + "\n".join(map(_bullet, dict.fromkeys(attributes))))
    for title, body in sections[1:]:
        if title not in ("Parameters", "Attributes"):
            text.append(f"{title}\n{'-' * len(title)}\n{body.strip()}")
    return "\n\n".join(text) + "\n"


def _bullet(block):
    """Format an attribute like the parameters that napoleon renders.

    Napoleon drops the underscore at the end of attribute names.
    """
    head, _, text = block.partition("\n")
    name, _, kind = re.sub(r"_(?=\W|$)", r"\\_", head).partition(" : ")
    line = f"- **{name}** (*{kind}*)"
    return f"{line} -- {' '.join(text.split())}" if text else line


def _facts(info):
    facts = [f"**Family:** {info.family}", f"**Fidelity:** {info.fidelity}"]
    if info.semi_supervised:
        facts.append("**Uses labels:** yes")
    if info.online:
        facts.append("**Online:** yes")
    if info.doi:
        facts.append(f"**Source:** `doi:{info.doi} "
                     f"<https://doi.org/{info.doi}>`__")
    return " | ".join(facts)


def _process_docstring(app, what, name, obj, options, lines):
    if (what == "class" and inspect.isclass(obj)
            and issubclass(obj, models.BaseDetector)):
        lines[:] = complete_docstring(obj).splitlines()


def _public_bases(app, name, obj, options, bases):
    """Replace private bases with the public classes they extend."""
    public = []
    for base in bases:
        if inspect.isclass(base) and "._" in base.__module__:
            base = base.__base__
        if base is not object:
            public.append(base)
    bases[:] = public


def _skip_member(app, what, name, obj, skip, options):
    # Added by scikit-learn for metadata routing, which is not used here.
    routing = re.fullmatch(r"set_\w+_request|get_metadata_routing", name)
    return True if routing else None


def _link_class_names(app, doctree):
    document = app.env.docname
    for node in list(doctree.findall(nodes.literal)):
        name = node.astext()
        target = TARGETS.get(name)
        if (target is None or document.endswith(target)
                or isinstance(node.parent, (nodes.title, nodes.reference,
                                            addnodes.pending_xref))):
            continue
        link = addnodes.pending_xref(
            "", refdomain="py", reftype="obj", reftarget=target,
            refexplicit=True, refwarn=True, refdoc=document)
        node.replace_self(link)
        link += node


def _resolve_short_names(app, env, node, contnode):
    """Resolve references to the module where a class is defined."""
    name = node.get("reftarget", "").rsplit(".", 1)[-1]
    target = TARGETS.get(name)
    if node.get("refdomain") != "py" or target is None:
        return None
    return env.get_domain("py").resolve_xref(
        env, node["refdoc"], app.builder, "obj", target, node, contnode)


def setup(app):
    missing = set(nsa_test_lab.__all__) - set(TARGETS) - {"__version__"}
    if missing:
        raise RuntimeError(f"Undocumented public names: {sorted(missing)}")
    # Before napoleon, which turns the sections into reST.
    app.connect("autodoc-process-docstring", _process_docstring, priority=100)
    app.connect("autodoc-process-bases", _public_bases)
    app.connect("autodoc-skip-member", _skip_member)
    app.connect("doctree-read", _link_class_names)
    app.connect("missing-reference", _resolve_short_names)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
