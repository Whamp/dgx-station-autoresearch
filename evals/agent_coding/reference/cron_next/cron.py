import re
from datetime import datetime, timedelta

MONTHS = {n: i + 1 for i, n in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())}
DAYS = {n: i for i, n in enumerate("SUN MON TUE WED THU FRI SAT".split())}
FIELDS = [(0, 59, None), (0, 23, None), (1, 31, None), (1, 12, MONTHS), (0, 7, DAYS)]
SHORTCUTS = {"@yearly": "0 0 1 1 *", "@annually": "0 0 1 1 *", "@monthly": "0 0 1 * *",
             "@weekly": "0 0 * * 0", "@daily": "0 0 * * *", "@midnight": "0 0 * * *", "@hourly": "0 * * * *"}
SEARCH_DAYS = 366 * 9


def _value(tok, lo, hi, names):
    if names and tok.upper() in names:
        v = names[tok.upper()]
    elif re.fullmatch(r"[0-9]+", tok):
        v = int(tok)
    else:
        raise ValueError(f"bad value {tok!r}")
    if not lo <= v <= hi:
        raise ValueError(f"{v} out of range {lo}-{hi}")
    return v


def _field(text, lo, hi, names):
    out = set()
    for item in text.split(","):
        rng, slash, step = item.partition("/")
        if slash:
            if not re.fullmatch(r"[0-9]+", step) or int(step) == 0:
                raise ValueError(f"bad step {step!r}")
            s = int(step)
        else:
            s = 1
        if rng == "*":
            a, b = lo, hi
        elif "-" in rng:
            x, y = rng.split("-", 1)
            a, b = _value(x, lo, hi, names), _value(y, lo, hi, names)
            if a > b:
                raise ValueError(f"range {rng!r} is reversed")
        else:
            a = _value(rng, lo, hi, names)
            b = hi if slash else a
        out.update(range(a, b + 1, s))
    return out


def next_run(expr, after):
    parts = SHORTCUTS.get(expr, expr).split()
    if len(parts) != 5:
        raise ValueError("need five fields")
    mins, hours, doms, months, dows = (_field(p, *f) for p, f in zip(parts, FIELDS))
    dows = {0 if d == 7 else d for d in dows}
    either = not parts[2].startswith("*") and not parts[4].startswith("*")
    start = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    times = sorted((h, m) for h in hours for m in mins)
    for i in range(SEARCH_DAYS):
        d = start.date() + timedelta(days=i)
        if d.month not in months:
            continue
        dm, dw = d.day in doms, d.isoweekday() % 7 in dows
        if not ((dm or dw) if either else (dm and dw)):
            continue
        for h, m in times:
            t = datetime(d.year, d.month, d.day, h, m)
            if t >= start:
                return t
    raise ValueError("expression never matches")
