from semver import compare, sort_versions


def test_simple():
    assert compare("1.2.3", "1.10.0") == -1
    assert compare("2.0.0", "2.0.0") == 0


def test_sort():
    assert sort_versions(["1.0.1", "1.0.0"]) == ["1.0.0", "1.0.1"]
