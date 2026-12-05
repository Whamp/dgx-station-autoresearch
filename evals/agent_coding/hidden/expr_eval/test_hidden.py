import pytest
from expr import EvalError, evaluate


@pytest.mark.parametrize("text, want", [
    ("(1 + 2) * 3", 9), ("10 - 4 - 3", 3), ("2 * 3 % 4", 2), ("100 / 10 / 5", 2.0), ("2 ** 3 ** 2", 512),
    ("-2 ** 2", -4), ("2 ** -1", 0.5), ("2 ** -2 ** 2", 0.0625), ("--3", 3), ("-+-3", 3), ("2 * -3", -6),
    ("2 - -3", 5), ("-3 ** 2 * 2", -18), ("(-2) ** 2", 4), ("7 // 2", 3), ("-7 // 2", -4), ("-7 % 3", 2),
    ("7 % -3", -2), ("7.5 // 2", 3.0), ("2 ** 3 * 2", 16), ("007 + 1", 8), ("\t1+\t2 ", 3),
])
def test_values(text, want):
    got = evaluate(text)
    assert got == want and type(got) is type(want), (text, got)


def test_types():
    assert type(evaluate("8 / 2")) is float
    assert type(evaluate("1 + 2")) is int
    assert type(evaluate("1.0 + 2")) is float
    assert type(evaluate("2 ** 10")) is int and evaluate("2 ** 10") == 1024
    assert type(evaluate("2 ** -1")) is float


def test_variables():
    v = {"x": 4, "rate": 0.5, "_y2": -1}
    assert evaluate("2 * x + _y2", v) == 7
    assert evaluate("x ** rate", v) == 2.0
    assert evaluate("-x ** 2", v) == -16
    assert v == {"x": 4, "rate": 0.5, "_y2": -1}


def test_functions():
    assert evaluate("max(1, 5, 3)") == 5
    assert evaluate("min(2, -1)") == -1
    assert evaluate("abs(-3) ** 2") == 9
    assert evaluate("max(min(4, 9), abs(-7))") == 7
    assert evaluate("max(1 + 2 * 3)") == 7
    assert evaluate("-abs(-2) ** 2") == -4
    assert evaluate("max ( 2 , 3 )") == 3


@pytest.mark.parametrize("text, pos", [
    ("1 + * 2", 4), ("(1 + 2", 6), ("1 2", 2), ("1 + 2)", 5), ("", 0), ("   ", 3), ("1 +", 3), (")", 0),
    ("(1, 2)", 2), ("5.+1", 1), (".5", 0), ("1.2.3", 3), ("2 & 3", 2), ("2 *** 3", 4), ("x + 1", 0),
    ("1 + y", 4), ("foo(1)", 0), ("1 + bar()", 4), ("abs(1, 2)", 0), ("max()", 0), ("10 / (5 - 5)", 3),
    ("7 % 0", 2), ("2 ** 3 // 0", 7), ("0 ** -1", 2), ("1 / 0.0", 2), ("abs(", 4), ("min(1,)", 6), ("()", 1),
])
def test_errors(text, pos):
    with pytest.raises(EvalError) as e:
        evaluate(text)
    assert e.value.position == pos, (text, e.value.position)
