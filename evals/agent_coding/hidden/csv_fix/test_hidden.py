import pytest
from csvparse import parse


def test_quoted_comma():
    assert parse('"x,y",z') == [["x,y", "z"]]


def test_newline_inside_quotes():
    assert parse('a,"line1\nline2",c\nd,e,f\n') == [["a", "line1\nline2", "c"], ["d", "e", "f"]]


def test_crlf():
    assert parse("a,b\r\nc,d\r\n") == [["a", "b"], ["c", "d"]]


def test_crlf_inside_quotes_kept():
    assert parse('"x\r\ny",z\r\n') == [["x\r\ny", "z"]]


def test_empty_text():
    assert parse("") == []


def test_empty_middle_line():
    assert parse("a\n\nb\n") == [["a"], [""], ["b"]]


def test_trailing_comma_and_empty_fields():
    assert parse("a,\n,b\n,,\n") == [["a", ""], ["", "b"], ["", "", ""]]


def test_no_trailing_newline():
    assert parse("a,b") == [["a", "b"]]


def test_empty_quoted_field():
    assert parse('"",x') == [["", "x"]]


def test_only_quotes_value():
    assert parse('""""') == [['"']]


def test_unterminated_quote():
    with pytest.raises(ValueError):
        parse('a,"oops\n')


def test_two_trailing_newlines():
    assert parse("a\n\n") == [["a"], [""]]
