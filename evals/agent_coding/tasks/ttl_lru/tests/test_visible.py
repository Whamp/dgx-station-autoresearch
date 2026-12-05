from lru import TTLCache


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_basic_get_set():
    c = TTLCache(2, 10, clock=Clock())
    c.set("a", 1)
    assert c.get("a") == 1
    assert c.get("missing", 5) == 5


def test_lru_eviction():
    c = TTLCache(2, 10, clock=Clock())
    c.set("a", 1)
    c.set("b", 2)
    c.get("a")
    c.set("c", 3)
    assert c.keys() == ["a", "c"]
