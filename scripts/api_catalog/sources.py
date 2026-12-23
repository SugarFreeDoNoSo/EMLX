"""Locked Sphinx index reader. No third-party documentation text is copied."""
from collections import Counter
from hashlib import sha256
from importlib import import_module, metadata
from pathlib import Path
import inspect
import re
import sys
import warnings
import zlib

SOURCES = {
    "numpy": ("2.3.0", "2.3", "https://numpy.org/doc/2.3/",
              "8ae781802037d4f1ae7c618bb0035fea9fdee25e8b4729d97ea000142953464c"),
    "scipy": ("1.16.2", "1.16.2", "https://docs.scipy.org/doc/scipy-1.16.2/",
              "ad2d5bd8cd27aaea046624f2218aa4be4a324e7c12aae71ecca5fc623c7c76fa"),
    "torch": ("2.8.0+cpu", "2.8", "https://docs.pytorch.org/docs/2.8/",
              "e091a7732729e65d9e2ad70b2d4655f7f8e1d309cad29303489db02d4d4f4a91"),
}
MISSING = object()


def inventory(cache, lib):
    import subprocess
    version, docs, base, digest = SOURCES[lib]
    file = Path(cache)/f"{lib}.inv"
    if not file.exists():
        payload = subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "60",
                                           base+"objects.inv"])
    else:
        payload = file.read_bytes()
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"{lib} inventory changed, review before updating the lock")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(payload)
    rows = zlib.decompress(payload.split(b"\n", 4)[4]).decode().splitlines()
    audit = dict(runtime=version, docs=docs, url=base+"objects.inv", sha256=digest,
                 entries=len(rows), roles=Counter())
    return parse(rows, base, audit), audit


def parse(lines, base, audit):
    entries = {}
    for line in lines:
        name, role, link = re.fullmatch(r"(.+?) (\S+:\S+) -?\d+ (\S+) .*", line).groups()
        audit["roles"][role] += 1
        if not role.startswith("py:"):
            continue
        if name in entries:
            raise ValueError(name)
        url = base + link.removesuffix("$") + (name if link.endswith("$") else "")
        entries[name] = (role[3:], url)
    return entries


def private(name):
    return any(p.startswith("_") and not p.endswith("__") for p in name.split("."))


def selected(name, modules):
    # Avoid importing CLIs, benchmarks, internal test modules or plugins for discovery.
    if name == "scipy.stats._result_classes":
        return True
    if private(name) or name.endswith(("mypy_plugin", ".__main__")):
        return False
    if name.startswith("torch."):
        return name.count(".") == 1 or name in modules
    return not name.startswith("numpy.distutils")


def load_modules(lib, entries, audit):
    if metadata.version(lib) != SOURCES[lib][0]:
        raise ValueError("wrong runtime version for "+lib)
    required = {n.rpartition(".")[0] for n, (r, _) in entries.items()
                if r in ("class", "function", "data", "exception")}
    modules = [n for n, (r, _) in entries.items() if r == "module"]
    audit["imports"] = {}
    for name in sorted(modules):
        audit["imports"][name] = attempt(name, required)
    return loaded(modules)


def loaded(modules):
    return {n: sys.modules[n] for n in modules if n in sys.modules and not private(n)}


def attempt(name, required):
    if not selected(name, required):
        return "not_requested"
    try:
        import_module(name)
        return "ok"
    except Exception as exc:  # Optional modules are still retained in the catalog.
        return type(exc).__name__


def resolve(name):
    parts = name.split(".")
    stop = next((i for i in range(len(parts), 0, -1) if ".".join(parts[:i]) in sys.modules), 0)
    obj = sys.modules.get(".".join(parts[:stop]), MISSING)
    for part in parts[stop:]:
        obj = member(obj, part)
    return obj


def member(obj, part):
    if obj is MISSING:
        return MISSING
    try:
        if inspect.ismodule(obj):
            return getattr(obj, part)
        value = inspect.getattr_static(obj, part)
        if isinstance(value, (staticmethod, classmethod)):
            return value.__func__
        return value
    except Exception:
        return MISSING


def exports(modules):
    for name, module in sorted(modules.items()):
        namespace = vars(module)
        for key in sorted(namespace.get("__all__", ())):
            if not key.startswith("_") and key.isidentifier():
                yield name+"."+key, member(module, key)


def methods(name, obj):
    # Legacy Torch dtype constructors project the same Tensor method table.
    if re.fullmatch(r"torch\.(?:cuda\.)?[A-Z]\w+Tensor", name):
        return
    yield from public_methods(name, obj)


def public_methods(name, obj):
    if inspect.isclass(obj):
        owners = (obj,)
    elif name.startswith("scipy.stats.") and callable(obj):
        owners = type(obj).__mro__
    else:
        return
    for key in sorted(set().union(*(vars(c) for c in owners))):
        if not key.startswith("_"):
            attr = member(obj, key)
            if callable(attr) and not inspect.isclass(attr):
                yield name+"."+key, attr


def collect(lib, cache):
    warnings.simplefilter("ignore", DeprecationWarning)
    entries, audit = inventory(cache, lib)
    modules = load_modules(lib, entries, audit)
    if lib == "numpy":
        audit["imports"]["numpy.lib.user_array"] = attempt("numpy.lib.user_array", set())
    objects = {n: resolve(n) for n in entries}
    for name, value in exports(modules):
        if callable(value):
            objects.setdefault(name, value)
            entries.setdefault(name, ("export", ""))
    add_methods(lib, entries, objects)
    return entries, objects, audit


def add_methods(lib, entries, objects):
    for n in sorted(objects):
        if private(n) or not n.startswith(lib+"."):
            continue
        for name, value in methods(n, objects[n]):
            objects.setdefault(name, value)
            entries.setdefault(name, ("runtime_method", ""))
