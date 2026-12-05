def _clean(intervals):
    out = []
    for s, e in intervals:
        if s > e:
            raise ValueError((s, e))
        if s < e:
            out.append((s, e))
    return out


def merge(intervals):
    res = []
    for s, e in sorted(_clean(intervals)):
        if res and s <= res[-1][1]:
            res[-1] = (res[-1][0], max(res[-1][1], e))
        else:
            res.append((s, e))
    return res


def insert(intervals, new):
    return merge(list(intervals) + [new])


def total_length(intervals):
    return sum(e - s for s, e in merge(intervals))


def subtract(a, b):
    a, b = merge(a), merge(b)
    out = []
    for s, e in a:
        cur = s
        for bs, be in b:
            if be <= cur or bs >= e:
                continue
            if bs > cur:
                out.append((cur, bs))
            cur = max(cur, be)
        if cur < e:
            out.append((cur, e))
    return merge(out)
