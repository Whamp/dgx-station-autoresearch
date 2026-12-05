# Interval set operations

Implement these functions in `intervals.py`. An interval is a tuple `(start, end)` of integers meaning the half-open range `[start, end)`.

- Any interval with `start > end` raises `ValueError`. Empty intervals (`start == end`) are ignored.
- `merge(intervals)`: return a sorted list of non-overlapping intervals covering the same points. Intervals that overlap or touch (`(1, 3)` and `(3, 5)`) are merged. Input may be unsorted and may be any iterable.
- `insert(intervals, new)`: return `merge` of `intervals` plus `new`.
- `total_length(intervals)`: number of integer points covered, counting overlaps once.
- `subtract(a, b)`: points covered by `a` but not by `b`, as a merged sorted list.
- Do not modify the input lists.
