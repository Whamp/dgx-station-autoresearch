import time
from collections import OrderedDict


class TTLCache:
    def __init__(self, capacity, ttl, clock=time.monotonic):
        if not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity")
        if not ttl > 0:
            raise ValueError("ttl")
        self.capacity, self.ttl, self.clock = capacity, ttl, clock
        self._d = OrderedDict()

    def _purge(self):
        now = self.clock()
        for k in [k for k, (_, exp) in self._d.items() if now >= exp]:
            del self._d[k]

    def _live(self, key):
        item = self._d.get(key)
        if item is None:
            return None
        if self.clock() >= item[1]:
            del self._d[key]
            return None
        return item

    def set(self, key, value):
        exp = self.clock() + self.ttl
        if self._live(key) is not None:
            self._d[key] = (value, exp)
            self._d.move_to_end(key)
            return
        if len(self._d) >= self.capacity:
            self._purge()
        while len(self._d) >= self.capacity:
            self._d.popitem(last=False)
        self._d[key] = (value, exp)

    def get(self, key, default=None):
        item = self._live(key)
        if item is None:
            return default
        self._d.move_to_end(key)
        return item[0]

    def delete(self, key):
        if self._live(key) is None:
            return False
        del self._d[key]
        return True

    def __contains__(self, key):
        return self._live(key) is not None

    def __len__(self):
        self._purge()
        return len(self._d)

    def keys(self):
        self._purge()
        return list(self._d)
