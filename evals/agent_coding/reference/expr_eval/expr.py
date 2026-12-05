import re


class EvalError(Exception):
    def __init__(self, message, position):
        super().__init__(message)
        self.position = position


TOKEN = re.compile(r"[ \t]*(?:(?P<num>[0-9]+(?:\.[0-9]+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)|(?P<op>\*\*|//|[-+*/%(),]))")
FUNCS = {"abs": (1, 1, abs), "min": (1, None, lambda *a: min(a)), "max": (1, None, lambda *a: max(a))}
BINARY = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b,
          "//": lambda a, b: a // b, "%": lambda a, b: a % b, "**": lambda a, b: a ** b}


def _tokens(text):
    out, i = [], 0
    while True:
        while i < len(text) and text[i] in " \t":
            i += 1
        if i == len(text):
            out.append(("end", None, i))
            return out
        m = TOKEN.match(text, i)
        if not m:
            raise EvalError(f"unexpected character {text[i]!r}", i)
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "num":
            val = float(val) if "." in val else int(val)
        out.append((kind, val, m.start(kind)))
        i = m.end()


class _Parser:
    def __init__(self, text, variables):
        self.toks = _tokens(text)
        self.i = 0
        self.vars = variables

    def peek(self):
        return self.toks[self.i]

    def take(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def is_op(self, *ops):
        k, v, _ = self.peek()
        return k == "op" and v in ops

    def fail(self, tok=None):
        k, v, pos = tok or self.peek()
        raise EvalError("unexpected end" if k == "end" else f"unexpected {v!r}", pos)

    def expect(self, op):
        if not self.is_op(op):
            self.fail()
        self.take()

    def apply(self, op, a, b):
        try:
            r = BINARY[op[1]](a, b)
        except ZeroDivisionError:
            raise EvalError("division by zero", op[2]) from None
        except OverflowError:
            raise EvalError("overflow", op[2]) from None
        if isinstance(r, complex):
            raise EvalError("result is not a real number", op[2])
        return r

    def additive(self):
        v = self.multiplicative()
        while self.is_op("+", "-"):
            op = self.take()
            v = self.apply(op, v, self.multiplicative())
        return v

    def multiplicative(self):
        v = self.unary()
        while self.is_op("*", "/", "//", "%"):
            op = self.take()
            v = self.apply(op, v, self.unary())
        return v

    def unary(self):
        if self.is_op("+", "-"):
            sign = self.take()[1]
            v = self.unary()
            return -v if sign == "-" else +v
        return self.power()

    def power(self):
        v = self.atom()
        if self.is_op("**"):
            op = self.take()
            v = self.apply(op, v, self.unary())
        return v

    def atom(self):
        k, v, pos = tok = self.take()
        if k == "num":
            return v
        if k == "op" and v == "(":
            r = self.additive()
            self.expect(")")
            return r
        if k == "name":
            if self.is_op("("):
                self.take()
                args = []
                if not self.is_op(")"):
                    args.append(self.additive())
                    while self.is_op(","):
                        self.take()
                        args.append(self.additive())
                self.expect(")")
                if v not in FUNCS:
                    raise EvalError(f"unknown function {v!r}", pos)
                lo, hi, fn = FUNCS[v]
                if len(args) < lo or (hi is not None and len(args) > hi):
                    raise EvalError(f"wrong number of arguments to {v}", pos)
                return fn(*args)
            if v not in self.vars:
                raise EvalError(f"unknown variable {v!r}", pos)
            return self.vars[v]
        self.fail(tok)


def evaluate(text, variables=None):
    p = _Parser(text, variables or {})
    v = p.additive()
    if p.peek()[0] != "end":
        p.fail()
    return v
