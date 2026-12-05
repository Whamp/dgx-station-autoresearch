import copy

import pytest
from jsonpatch import PatchError, apply_patch


def P(doc, *ops):
    return apply_patch(doc, list(ops))


def test_rfc_examples():
    assert P({"foo": "bar"}, {"op": "add", "path": "/baz", "value": "qux"}) == {"foo": "bar", "baz": "qux"}
    assert P({"foo": ["bar", "baz"]}, {"op": "add", "path": "/foo/1", "value": "qux"}) == {"foo": ["bar", "qux", "baz"]}
    assert P({"baz": "qux", "foo": "bar"}, {"op": "replace", "path": "/baz", "value": "boo"}) == {"baz": "boo", "foo": "bar"}
    assert P({"foo": {"bar": "baz", "waldo": "fred"}, "qux": {"corge": "grault"}},
             {"op": "move", "from": "/foo/waldo", "path": "/qux/thud"}) == \
        {"foo": {"bar": "baz"}, "qux": {"corge": "grault", "thud": "fred"}}
    assert P({"foo": ["all", "grass", "cows", "eat"]}, {"op": "move", "from": "/foo/1", "path": "/foo/3"}) == \
        {"foo": ["all", "cows", "eat", "grass"]}
    assert P({"foo": "bar"}, {"op": "add", "path": "/child", "value": {"grandchild": {}}}) == \
        {"foo": "bar", "child": {"grandchild": {}}}
    assert P({"foo": ["bar"]}, {"op": "add", "path": "/foo/-", "value": ["abc", "def"]}) == {"foo": ["bar", ["abc", "def"]]}


def test_extra_members_ignored():
    assert P({"foo": "bar"}, {"op": "add", "path": "/baz", "value": "qux", "xyz": 123}) == {"foo": "bar", "baz": "qux"}


def test_escapes():
    doc = {"/": 9, "~1": 10, "a/b": 1, "m~n": 2, "": 3}
    P(doc, {"op": "test", "path": "/~01", "value": 10})
    assert P(doc, {"op": "test", "path": "/a~1b", "value": 1}, {"op": "test", "path": "/m~0n", "value": 2}) == doc
    assert P(doc, {"op": "replace", "path": "/", "value": 4})[""] == 4
    assert P(doc, {"op": "remove", "path": "/~1"}) == {"~1": 10, "a/b": 1, "m~n": 2, "": 3}


def test_numeric_member_name_in_dict():
    assert P({"0": "x"}, {"op": "replace", "path": "/0", "value": "y"}) == {"0": "y"}
    assert P({}, {"op": "add", "path": "/01", "value": 1}) == {"01": 1}


def test_list_end_and_length():
    assert P([1, 2], {"op": "add", "path": "/2", "value": 3}) == [1, 2, 3]
    assert P([1, 2], {"op": "add", "path": "/-", "value": 3}) == [1, 2, 3]
    assert P([1, 2], {"op": "add", "path": "/0", "value": 0}) == [0, 1, 2]


def test_whole_document():
    assert P({"a": 1}, {"op": "replace", "path": "", "value": [1]}) == [1]
    assert P({"a": 1}, {"op": "add", "path": "", "value": {"b": 2}}) == {"b": 2}
    assert P({"a": 1}, {"op": "test", "path": "", "value": {"a": 1.0}}) == {"a": 1}


def test_null_value_is_present():
    assert P({"a": 1}, {"op": "add", "path": "/b", "value": None}) == {"a": 1, "b": None}
    assert P({"a": 1}, {"op": "replace", "path": "/a", "value": None}) == {"a": None}
    assert P({"a": None}, {"op": "test", "path": "/a", "value": None}) == {"a": None}


def test_move_same_path_and_copy():
    assert P({"a": {"b": 1}}, {"op": "move", "from": "/a", "path": "/a"}) == {"a": {"b": 1}}
    assert P({"a": [1, 2, 3]}, {"op": "move", "from": "/a/0", "path": "/a/-"}) == {"a": [2, 3, 1]}
    assert P({"a": {"x": 1}}, {"op": "copy", "from": "/a", "path": "/b"}) == {"a": {"x": 1}, "b": {"x": 1}}


def test_copy_is_deep():
    out = P({"a": {"x": [1]}}, {"op": "copy", "from": "/a", "path": "/b"}, {"op": "add", "path": "/b/x/-", "value": 2},
            {"op": "add", "path": "/b/y", "value": 3})
    assert out == {"a": {"x": [1]}, "b": {"x": [1, 2], "y": 3}}


def test_test_equality_rules():
    doc = {"n": 1, "f": 2.5, "t": True, "s": "1", "l": [1, 2], "d": {"a": 1, "b": [True]}}
    P(doc, {"op": "test", "path": "/n", "value": 1.0})
    P(doc, {"op": "test", "path": "/d", "value": {"b": [True], "a": 1}})
    for path, value in [("/t", 1), ("/n", True), ("/s", 1), ("/n", "1"), ("/l", [2, 1]), ("/l", [1, 2, 3]),
                        ("/d", {"a": 1}), ("/d", {"a": 1, "b": [1]}), ("/n", None), ("/f", 2)]:
        with pytest.raises(PatchError):
            P(doc, {"op": "test", "path": path, "value": value})


def test_inputs_not_modified_or_shared():
    doc = {"a": [1, {"b": 2}]}
    val = {"c": [3]}
    patch = [{"op": "add", "path": "/v", "value": val}, {"op": "add", "path": "/a/1/z", "value": 0},
             {"op": "remove", "path": "/a/0"}]
    doc0, patch0 = copy.deepcopy(doc), copy.deepcopy(patch)
    out = apply_patch(doc, patch)
    assert out == {"a": [{"b": 2, "z": 0}], "v": {"c": [3]}}
    assert doc == doc0 and patch == patch0
    out["v"]["c"].append(4)
    out["a"].append(5)
    assert val == {"c": [3]} and doc == doc0


def test_failure_leaves_input_unchanged():
    doc = {"a": [1, 2]}
    with pytest.raises(PatchError):
        P(doc, {"op": "add", "path": "/a/-", "value": 3}, {"op": "remove", "path": "/missing"})
    assert doc == {"a": [1, 2]}


@pytest.mark.parametrize("ops", [
    [{"op": "add", "path": "/baz/bat", "value": "qux"}],
    [{"op": "add", "path": "/a/3", "value": 0}],
    [{"op": "add", "path": "/a/01", "value": 0}],
    [{"op": "add", "path": "/a/-1", "value": 0}],
    [{"op": "remove", "path": "/a/-"}],
    [{"op": "remove", "path": "/a/2"}],
    [{"op": "remove", "path": "/nope"}],
    [{"op": "remove", "path": ""}],
    [{"op": "replace", "path": "/nope", "value": 1}],
    [{"op": "replace", "path": "/a/2", "value": 1}],
    [{"op": "add", "path": "a", "value": 1}],
    [{"op": "add", "path": "/~2", "value": 1}],
    [{"op": "add", "path": "/s/x", "value": 1}],
    [{"op": "add", "path": "/s/x/y", "value": 1}],
    [{"op": "add", "path": "/x"}],
    [{"op": "replace", "path": "/s"}],
    [{"op": "test", "path": "/s"}],
    [{"op": "move", "path": "/b"}],
    [{"op": "copy", "path": "/b"}],
    [{"op": "move", "from": "/o", "path": "/o/child"}],
    [{"op": "move", "from": "/nope", "path": "/nope"}],
    [{"op": "copy", "from": "/nope", "path": "/b"}],
    [{"op": "frobnicate", "path": "/a"}],
    [{"path": "/a"}],
    [{"op": "remove"}],
    [{"op": "test", "path": "/s", "value": "other"}],
])
def test_errors(ops):
    with pytest.raises(PatchError):
        apply_patch({"a": [1, 2], "s": "str", "o": {"k": 1}}, ops)
