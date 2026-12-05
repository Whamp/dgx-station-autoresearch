# JSON Patch

Implement `apply_patch(doc, patch)` in `jsonpatch.py`, following JSON Patch (RFC 6902) with JSON Pointer paths (RFC 6901). `doc` is a JSON value made of `dict`, `list`, `str`, `int`, `float`, `bool` and `None`. `patch` is a list of operation objects (`dict`s). The function returns the patched document.

- Do not modify `doc` or `patch`. The result must not share any `dict` or `list` with `doc` or `patch`.
- Apply the operations in order. If any operation fails, raise `PatchError` (already defined in `jsonpatch.py`). Never raise any other exception type for bad input.

## Paths

A path is a JSON Pointer. `""` is the whole document. Any other path starts with `/` and is a list of reference tokens separated by `/`. In a token, `~1` stands for `/` and `~0` stands for `~`; a `~` followed by anything else is an error. So `/a~1b` is the member `"a/b"`, and `/` is the member named `""` (an empty name).

- In a `dict`, a token is a member name, even when it looks like a number.
- In a `list`, a token is an index: `0` or a decimal number without leading zeros. For `add` only, the final token may also be `-` (the end of the list) or an index equal to the list's length.
- Every token except the last must exist. Going through a value that is not a `dict` or a `list` is an error.

## Operations

Each operation has `op` and `path`. Other members that an operation does not use are ignored. A required member that is missing is an error, but a member whose value is `None` (JSON `null`) is present.

| `op` | Members | Effect |
| --- | --- | --- |
| `add` | `value` | In a `dict`, set the member (replacing an existing one). In a `list`, insert before the index. At `""`, replace the whole document. |
| `remove` | | Remove the target, which must exist. Removing `""` is an error. |
| `replace` | `value` | The target must exist; replace its value. At `""`, replace the whole document. |
| `move` | `from` | Remove the value at `from` and add it at `path`. `from` must not be a proper prefix of `path` (you cannot move a value into its own child). Moving to the same path changes nothing, but `from` must exist. |
| `copy` | `from` | Add a copy of the value at `from` at `path`. |
| `test` | `value` | The target must equal `value`, or the patch fails. |

Any other `op` is an error.

## Equality for `test`

Values are equal when they are the same JSON value: numbers are equal by numeric value (`1` equals `1.0`); strings, `true`, `false` and `null` equal only themselves (so `true` does not equal `1`, and `"1"` does not equal `1`); lists are equal when they have the same length and equal items in the same order; dicts are equal when they have the same member names and equal values, in any order.
