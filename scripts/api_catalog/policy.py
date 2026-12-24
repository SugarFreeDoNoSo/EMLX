"""Classification policy. Listed phases live in ROADMAP.md."""
import inspect
import re
from collections import defaultdict

from sources import MISSING, private

EXTRA = {"export", "runtime_method"}
KINDS = {"class", "exception", "function", "method", "callable_data"}
RULES = [
    ("P6", "distributed", r"distributed|multiprocessing|futures|parallel"),
    ("P6", "devices", r"cuda|mps|xpu|mtia|cpu|accelerator|backends|amp|Stream|Event|device"),
    ("P6", "compiler", r"compiler|compile|jit|fx|export|onnx|library|profiler|monitor|ao|quantization"),
    ("P5", "io", r"io|datasets|serialization|save|load|savez.*|savetxt|loadtxt|genfromtxt|fromfile|tofile|memmap|DataLoader|hub|package"),
    ("P5", "io", r"utils.data|utils.tensorboard|utils.dlpack"),
    ("P5", "tools", r"testing|distutils|f2py|typing|ctypeslib|utils|version|exceptions|overrides"),
    ("P5", "strings", r"char|strings|str_|bytes_|rec|record|recarray"),
    ("P3", "autograd", r"autograd|func|backward|grad|requires_grad_|no_grad|enable_grad|detach_?|inference_mode"),
    ("P3", "optimizers", r"optim"),
    ("P3", "neural", r"nn"),
    ("P4", "statistics", r"distributions|histogram.*|quantile|percentile|cov|corrcoef|median|nanmedian"),
    ("P2", "sparse", r"sparse|sparse_.*|to_sparse.*"),
    ("P2", "linalg", r"linalg|matmul|mm|bmm|dot|vdot|inner|outer|einsum|tensordot|matrix|matlib|svd|cholesky|qr|eig.*|solve|norm|det|inv|cross"),
    ("P2", "fft", r"fft|fftpack|signal"),
    ("P2", "special", r"special|polynomial|poly.*|emath"),
    ("P1", "random", r"random|quasirandom|Generator|rand.*|seed|manual_seed|normal|bernoulli|multinomial"),
    ("P1", "reductions", r"sum|prod|mean|std|var|all|any|min|max|arg.*|cum.*|nan.*|amax|amin"),
    ("P1", "shape", r"reshape|view|resize.*|broadcast.*|transpose|permute|expand.*|concat.*|cat|stack|split|squeeze|unsqueeze|flatten|ravel|stride|swapaxes|moveaxis"),
    ("P1", "creation", r"array|asarray|tensor|as_tensor|empty.*|ones.*|zeros.*|full.*|arange|linspace|eye|from_numpy|from_dlpack|dtype|dtypes"),
]
COMPILED = [(phase, cat, re.compile(r"^(?:"+pattern+r")(?:\.|$)")) for phase, cat, pattern in RULES]


def classify(name):
    root, _, path = name.partition(".")
    if root == "scipy":
        return "P4", "scipy."+(path.split(".")[0] or "root")
    clean = re.sub(r"^(Tensor|ndarray)\.", "", path)
    for phase, category, pattern in COMPILED:
        if pattern.match(clean):
            return phase, category
    if root == "numpy" and path.startswith("ma."):
        return "P1", "masked"
    return "P1", "tensor_core" if root == "torch" else "array_core"


def kind(role, obj):
    if role == "runtime_method":
        return "method"
    if role in ("export", "attribute", "data") and inspect.isclass(obj):
        return "class"
    if role == "export":
        return "function"
    if role in {"attribute", "data"} and callable(obj):
        return "callable_data"
    return role


def scope(lib, name, role, typ):
    if not name.startswith(lib+".") and name != lib:
        return "foreign"
    if name.startswith("scipy.stats._result_classes.") and typ == "method":
        return "documented"
    if private(name):
        return "internal"
    if typ not in KINDS:
        return "context"
    return "supplement" if role in EXTRA else "documented"


def alias_doc(name, obj, entries):
    doc = getattr(obj, "__doc__", "") or ""
    if not isinstance(doc, str):
        return None
    match = re.search(r"(?im)^\s*alias (?:for|of)\s+(?::\w+:)?`+~?([\w.]+)`+", doc)
    if not match:
        return None
    target = match[1]
    if "." not in target:
        target = name.rpartition(".")[0]+"."+target
    return target if target in entries and target != name else None


def identity(name, obj, objects, role):
    # Distribution methods share code but are bound to different distributions.
    parent = objects.get(name.rpartition(".")[0])
    if role in ("method", "runtime_method"):
        return id(obj), id(parent)
    return id(obj)


def anchor_link(name, anchor, objects):
    if anchor not in objects or anchor == name:
        return False
    left, right = objects[name], objects[anchor]
    return left is MISSING or right is MISSING or left is right


def links(entries, objects, kinds):
    seen = {}
    for name, (role, url) in sorted(entries.items()):
        obj = objects[name]
        anchor = url.partition("#")[2]
        if name == "ndpointer":
            yield name, "numpy.ctypeslib.ndpointer", "qualified_reference"
        if anchor_link(name, anchor, objects):
            yield name, anchor, "sphinx_anchor"
        if kinds[name] not in KINDS or not callable(obj):
            continue
        key = identity(name, obj, objects, role)
        other = seen.setdefault(key, name)
        if name != other:
            yield name, other, "identity"
        target = alias_doc(name, obj, entries)
        if kinds.get(target) == kinds[name]:
            yield name, target, "docstring"


def groups(entries, edges, scopes):
    graph = defaultdict(set)
    preferred = set()
    for left, right, reason in edges:
        graph[left].add(right)
        graph[right].add(left)
        if reason != "identity":
            preferred.add(right)
    def rank(n):
        return ({"documented": 0, "supplement": 1}.get(scopes[n], 2),
                n not in preferred, n.count("."), len(n), n)
    names = {}
    for name in entries:
        if name not in names:
            component = connected(graph, name)
            canonical = min(component, key=rank)
            names.update(dict.fromkeys(component, canonical))
    return names


def connected(graph, start):
    visited = set()
    stack = [start]
    while stack:
        node = stack.pop()
        if node not in visited:
            visited.add(node)
            stack.extend(graph[node]-visited)
    return visited


REASONS = {
    "foreign": "Referencia externa o sin namespace propio",
    "internal": "Ruta interna documentada, comprobar su alias público",
    "context": "Módulo, atributo, propiedad o dato sin contrato invocable confirmado",
}


def mapping(name, audience, phase, spelling):
    if audience in REASONS:
        return "no_aplicable", "", REASONS[audience], ""
    if spelling in ("numpy.add", "torch.add", "torch.Tensor.add"):
        return ("parcial", "eml_recurrence.add",
                "Suma funcional CPU FP32/64 de arrays NumPy de igual forma, sin promoción, "
                "broadcasting, out, alpha ni método Tensor",
                "python/tests/test_add.py|scripts/check_add.py")
    if name in ("torch.optim.SGD", "torch.optim.SGD.step"):
        return ("parcial", "eml_recurrence.training.sgd_step",
                "Solo SGD sin momentum para tau y omega, sin clase ni grupos de parámetros",
                "python/tests/test_training.py#TrainingTests.test_step|benchmarks/training/results/")
    reason = {
        "P1": "Sin API general de arrays propia, NumPy es una dependencia",
        "P2": "Sin contrato general de álgebra o transformadas",
        "P3": "El VJP manual y el ajuste de dos escalares no cubren esta API",
        "P4": "Sin equivalente científico validado para este contrato",
        "P5": "Requiere contrato auxiliar o adaptador propio",
        "P6": "Requiere backend, infraestructura o integración específica",
    }
    return "pendiente", "", reason[phase], ""
