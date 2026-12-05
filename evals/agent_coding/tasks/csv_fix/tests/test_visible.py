from csvparse import parse


def test_simple():
    assert parse("a,b\nc,d\n") == [["a", "b"], ["c", "d"]]


def test_escaped_quote():
    assert parse('a,"say ""hi""",b') == [["a", 'say "hi"', "b"]]
