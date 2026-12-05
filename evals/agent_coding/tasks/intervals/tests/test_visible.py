from intervals import merge, total_length


def test_merge_overlap():
    assert merge([(1, 4), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]


def test_total_length():
    assert total_length([(0, 2), (5, 6)]) == 3
