# TTL LRU cache

Implement `TTLCache` in `lru.py`.

`TTLCache(capacity, ttl, clock=time.monotonic)`
- `capacity` must be an int >= 1 and `ttl` a number > 0, otherwise raise `ValueError`.
- `clock` is a zero-argument function returning the current time in seconds. An entry set at time `t` expires at `t + ttl` (it is expired when `clock() >= t + ttl`).
- `set(key, value)`: insert or update. Updating an existing live key replaces its value, resets its TTL and marks it most recently used. If inserting a new key would exceed `capacity`, first discard all expired entries, then evict the least recently used live entry if still needed.
- `get(key, default=None)`: return the value of a live key and mark it most recently used; return `default` for missing or expired keys.
- `delete(key)`: remove the key; return `True` if a live entry was removed, else `False`.
- `key in cache`: `True` only for live keys. It does NOT change recency.
- `len(cache)`: number of live (unexpired) entries.
- `keys()`: list of live keys ordered from least to most recently used.

Expired entries must never be visible through any method.
