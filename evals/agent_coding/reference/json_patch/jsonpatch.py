import copy
import re


class PatchError(Exception):
    """Raised when a patch cannot be applied."""


def _tokens(ptr):
    if not isinstance(ptr, str):
        raise PatchError("path must be a string")
    if ptr == "":
        return []
    if not ptr.startswith("/"):
        raise PatchError(f"bad pointer {ptr!r}")
    out = []
    for t in ptr[1:].split("/"):
        if re.search(r"~(?![01])", t):
            raise PatchError(f"bad escape in {ptr!r}")
        out.append(t.replace("~1", "/").replace("~0", "~"))
    return out


def _index(arr, tok, for_add):
    if for_add and tok == "-":
        return len(arr)
    if not re.fullmatch(r"0|[1-9][0-9]*", tok):
        raise PatchError(f"bad index {tok!r}")
    i = int(tok)
    if i > len(arr) or (i == len(arr) and not for_add):
        raise PatchError(f"index {i} out of range")
    return i


def _parent(doc, toks):
    cur = doc
    for t in toks[:-1]:
        cur = _child(cur, t)
    if not isinstance(cur, (dict, list)):
        raise PatchError("parent is not a container")
    return cur, toks[-1]


def _child(cur, t):
    if isinstance(cur, dict):
        if t not in cur:
            raise PatchError(f"no member {t!r}")
        return cur[t]
    if isinstance(cur, list):
        return cur[_index(cur, t, False)]
    raise PatchError("cannot go through a scalar")


def _get(doc, toks):
    if not toks:
        return doc
    p, t = _parent(doc, toks)
    return _child(p, t)


def _add(doc, toks, value):
    if not toks:
        return value
    p, t = _parent(doc, toks)
    if isinstance(p, dict):
        p[t] = value
    else:
        p.insert(_index(p, t, True), value)
    return doc


def _remove(doc, toks):
    if not toks:
        raise PatchError("cannot remove the whole document")
    p, t = _parent(doc, toks)
    if isinstance(p, dict):
        if t not in p:
            raise PatchError(f"no member {t!r}")
        return p.pop(t)
    return p.pop(_index(p, t, False))


def _equal(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _member(op, name):
    if name not in op:
        raise PatchError(f"operation needs {name!r}")
    return op[name]


def apply_patch(doc, patch):
    doc = copy.deepcopy(doc)
    for op in patch:
        if not isinstance(op, dict):
            raise PatchError("operation must be an object")
        kind = _member(op, "op")
        path = _tokens(_member(op, "path"))
        if kind == "add":
            doc = _add(doc, path, copy.deepcopy(_member(op, "value")))
        elif kind == "remove":
            _remove(doc, path)
        elif kind == "replace":
            value = copy.deepcopy(_member(op, "value"))
            _get(doc, path)
            if path:
                _remove(doc, path)
            doc = _add(doc, path, value)
        elif kind == "move":
            src = _tokens(_member(op, "from"))
            if len(src) < len(path) and path[:len(src)] == src:
                raise PatchError("cannot move a value into its own child")
            if src == path:
                _get(doc, path)
                continue
            doc = _add(doc, path, _remove(doc, src))
        elif kind == "copy":
            src = _tokens(_member(op, "from"))
            doc = _add(doc, path, copy.deepcopy(_get(doc, src)))
        elif kind == "test":
            if not _equal(_get(doc, path), _member(op, "value")):
                raise PatchError("test failed")
        else:
            raise PatchError(f"unknown op {kind!r}")
    return doc
