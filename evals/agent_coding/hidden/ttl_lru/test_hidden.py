import pytest
from lru import TTLCache


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_expiry_boundary():
    k = Clock(); c = TTLCache(3, 5, clock=k)
    c.set("a", 1)
    k.t = 4.999
    assert c.get("a") == 1
    k.t = 5.0
    assert c.get("a") is None
    assert "a" not in c
    assert len(c) == 0


def test_update_resets_ttl_and_recency():
    k = Clock(); c = TTLCache(2, 5, clock=k)
    c.set("a", 1); c.set("b", 2)
    k.t = 4
    c.set("a", 10)
    k.t = 6
    assert c.get("a") == 10
    assert c.get("b") is None
    k.t = 8.9
    assert c.get("a") == 10


def test_contains_does_not_refresh():
    k = Clock(); c = TTLCache(2, 100, clock=k)
    c.set("a", 1); c.set("b", 2)
    assert "a" in c
    c.set("c", 3)
    assert c.keys() == ["b", "c"]


def test_expired_purged_before_lru_eviction():
    k = Clock(); c = TTLCache(2, 5, clock=k)
    c.set("old", 1)
    k.t = 3
    c.set("live", 2)
    c.get("old")  # old becomes MRU but will expire first
    k.t = 5.5
    c.set("new", 3)
    assert c.keys() == ["live", "new"]


def test_len_and_keys_exclude_expired():
    k = Clock(); c = TTLCache(5, 5, clock=k)
    c.set("a", 1)
    k.t = 2; c.set("b", 2)
    k.t = 6
    assert len(c) == 1
    assert c.keys() == ["b"]


def test_delete():
    k = Clock(); c = TTLCache(2, 5, clock=k)
    c.set("a", 1)
    assert c.delete("a") is True
    assert c.delete("a") is False
    c.set("b", 2); k.t = 10
    assert c.delete("b") is False


def test_get_refreshes_recency():
    c = TTLCache(3, 100, clock=Clock())
    for x in "abc":
        c.set(x, x)
    c.get("a")
    assert c.keys() == ["b", "c", "a"]


@pytest.mark.parametrize("cap,ttl", [(0, 1), (-1, 1), (1, 0), (1, -2)])
def test_invalid_args(cap, ttl):
    with pytest.raises(ValueError):
        TTLCache(cap, ttl)


def test_none_value_is_stored():
    c = TTLCache(1, 10, clock=Clock())
    c.set("a", None)
    assert "a" in c
    assert c.get("a", "d") is None
