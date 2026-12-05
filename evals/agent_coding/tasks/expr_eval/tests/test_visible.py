import pytest
from expr import EvalError, evaluate


def test_precedence():
    assert evaluate("1 + 2 * 3") == 7


def test_unknown_character():
    with pytest.raises(EvalError) as e:
        evaluate("2 $ 3")
    assert e.value.position == 2
