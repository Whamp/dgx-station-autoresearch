import pytest
from semver import parse, compare, sort_versions

CHAIN = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta", "1.0.0-beta.2",
         "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]


def test_spec_chain():
    for a, b in zip(CHAIN, CHAIN[1:]):
        assert compare(a, b) == -1, (a, b)
        assert compare(b, a) == 1, (b, a)


def test_sort_chain():
    assert sort_versions(list(reversed(CHAIN))) == CHAIN


def test_build_ignored_and_stable():
    v = ["1.0.0+b2", "1.0.0-rc.1", "1.0.0+b1", "1.0.0"]
    assert sort_versions(v) == ["1.0.0-rc.1", "1.0.0+b2", "1.0.0+b1", "1.0.0"]
    assert compare("1.0.0+zzz", "1.0.0+aaa") == 0


def test_numeric_vs_alnum():
    assert compare("1.0.0-1", "1.0.0-a") == -1
    assert compare("1.0.0-10", "1.0.0-9") == 1
    assert compare("1.0.0-a10", "1.0.0-a9") == -1
    assert compare("1.0.0-B", "1.0.0-a") == -1


def test_hyphen_identifiers():
    parse("1.0.0-x-y-z.--")
    assert compare("1.0.0-x-y", "1.0.0-x-y-z") == -1


@pytest.mark.parametrize("bad", ["1.2", "1.2.3.4", "01.2.3", "1.02.3", "1.2.03", "v1.2.3", "1.2.3-",
                                 "1.2.3-01", "1.2.3-a..b", "1.2.3+", "1.2.3+a..b", "1.2.3-a$", "", "a.b.c", "1.2.-3"])
def test_invalid(bad):
    with pytest.raises(ValueError):
        parse(bad)


def test_valid_edge_cases():
    for good in ["0.0.0", "1.2.3-0", "1.2.3-0a", "1.2.3+001", "1.2.3-alpha+exp.sha.5114f85"]:
        parse(good)


def test_input_not_modified():
    v = ["2.0.0", "1.0.0"]
    sort_versions(v)
    assert v == ["2.0.0", "1.0.0"]


def test_large_numbers():
    assert compare("1.0.0", "1.0.99999999999999999999") == -1
