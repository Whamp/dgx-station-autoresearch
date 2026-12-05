import pytest
from intervals import merge, insert, total_length, subtract


def test_touching_merge():
    assert merge([(3, 5), (1, 3)]) == [(1, 5)]


def test_nested_and_unsorted():
    assert merge([(5, 20), (1, 2), (6, 7), (19, 25)]) == [(1, 2), (5, 25)]


def test_empty_ignored():
    assert merge([(4, 4), (1, 2)]) == [(1, 2)]
    assert merge([]) == []


def test_generator_input():
    assert merge(x for x in [(2, 3), (0, 1)]) == [(0, 1), (2, 3)]


def test_invalid():
    with pytest.raises(ValueError):
        merge([(3, 1)])
    with pytest.raises(ValueError):
        insert([(0, 1)], (5, 2))


def test_insert_bridges():
    assert insert([(1, 3), (6, 9)], (2, 6)) == [(1, 9)]


def test_input_not_modified():
    a = [(5, 6), (1, 2)]
    insert(a, (0, 10))
    assert a == [(5, 6), (1, 2)]


def test_total_length_overlap():
    assert total_length([(0, 10), (5, 15), (20, 21)]) == 16


def test_subtract_middle():
    assert subtract([(0, 10)], [(3, 5)]) == [(0, 3), (5, 10)]


def test_subtract_edges_and_multiple():
    assert subtract([(0, 10), (20, 30)], [(0, 2), (8, 22), (29, 40)]) == [(2, 8), (22, 29)]


def test_subtract_all_and_none():
    assert subtract([(1, 4)], [(0, 9)]) == []
    assert subtract([(1, 4)], []) == [(1, 4)]
    assert subtract([], [(1, 2)]) == []


def test_subtract_unmerged_inputs():
    assert subtract([(0, 5), (3, 8)], [(4, 4), (6, 7), (2, 3)]) == [(0, 2), (3, 6), (7, 8)]
