import re
from functools import cmp_to_key

_ID = re.compile(r"^[0-9A-Za-z-]+$")
_NUM = re.compile(r"^(0|[1-9][0-9]*)$")


def parse(s):
    if not isinstance(s, str):
        raise ValueError(s)
    core, plus, build = s.partition("+")
    if plus and (not build or not all(_ID.match(x) for x in build.split("."))):
        raise ValueError(s)
    core, dash, pre = core.partition("-")
    parts = core.split(".")
    if len(parts) != 3 or not all(_NUM.match(p) for p in parts):
        raise ValueError(s)
    ids = []
    if dash:
        if not pre:
            raise ValueError(s)
        for x in pre.split("."):
            if not _ID.match(x):
                raise ValueError(s)
            if x.isdigit():
                if not _NUM.match(x):
                    raise ValueError(s)
                ids.append(int(x))
            else:
                ids.append(x)
    return tuple(int(p) for p in parts), ids


def _cmp_ids(a, b):
    for x, y in zip(a, b):
        if x == y:
            continue
        if isinstance(x, int) and isinstance(y, int):
            return -1 if x < y else 1
        if isinstance(x, int):
            return -1
        if isinstance(y, int):
            return 1
        return -1 if x < y else 1
    return (len(a) > len(b)) - (len(a) < len(b))


def compare(a, b):
    (ca, pa), (cb, pb) = parse(a), parse(b)
    if ca != cb:
        return -1 if ca < cb else 1
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    return _cmp_ids(pa, pb)


def sort_versions(versions):
    return sorted(versions, key=cmp_to_key(compare))
