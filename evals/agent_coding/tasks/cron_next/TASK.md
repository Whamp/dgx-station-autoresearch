# Next cron run time

Implement `next_run(expr, after)` in `cron.py`. It returns the first time strictly after `after` that matches the cron expression `expr`, as a `datetime` whose seconds and microseconds are 0. `after` is a naive `datetime`. Ignore time zones and daylight saving time.

## Expression

An expression has five fields separated by one or more spaces:

| Field | Values | Names |
| --- | --- | --- |
| minute | 0–59 | |
| hour | 0–23 | |
| day of month | 1–31 | |
| month | 1–12 | `JAN`–`DEC` |
| day of week | 0–7 (0 and 7 are both Sunday) | `SUN`–`SAT` |

Each field is a comma-separated list of items. An item is one of:

- `*`: every value of the field.
- `N`: one value.
- `A-B`: every value from A to B, inclusive. A must not be greater than B.
- Any of the above followed by `/S`: every S-th value of that range, starting at its first value. `N/S` means from N to the field's maximum, every S-th value. S must be a positive integer.

Names are case-insensitive and are allowed only in the month and day-of-week fields, anywhere a number is allowed there (for example `MON-FRI` or `jan,jul`).

## Matching days

A day field is *restricted* when its text does not start with `*`. If both the day-of-month field and the day-of-week field are restricted, a day matches when either field matches it. Otherwise, a day matches when both fields match it. The month, hour and minute must always match.

## Shortcuts

The whole expression can instead be one of these shortcuts, written exactly as shown:

| Shortcut | Same as |
| --- | --- |
| `@yearly`, `@annually` | `0 0 1 1 *` |
| `@monthly` | `0 0 1 * *` |
| `@weekly` | `0 0 * * 0` |
| `@daily`, `@midnight` | `0 0 * * *` |
| `@hourly` | `0 * * * *` |

## Errors

Raise `ValueError` for any invalid expression: a wrong number of fields, a value out of range, an unknown name or shortcut, an empty item, a step that is not a positive integer, a range whose start is greater than its end, or any other text that does not follow the rules above.

Also raise `ValueError` when the expression can never match, for example `0 0 30 2 *`. You may stop searching after some number of years, but search at least 8 years ahead, so that a February 29 schedule always finds the next leap day. Each call must return within one second.
