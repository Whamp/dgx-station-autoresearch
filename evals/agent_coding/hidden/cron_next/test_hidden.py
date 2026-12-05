from datetime import datetime as D

import pytest
from cron import next_run


@pytest.mark.parametrize("expr, after, want", [
    ("* * * * *", D(2026, 3, 10, 10, 0, 30), D(2026, 3, 10, 10, 1)),
    ("* * * * *", D(2026, 3, 10, 10, 1), D(2026, 3, 10, 10, 2)),
    ("59 23 * * *", D(2026, 12, 31, 23, 58, 59, 999999), D(2026, 12, 31, 23, 59)),
    ("*/15 * * * *", D(2026, 3, 10, 10, 45), D(2026, 3, 10, 11, 0)),
    ("5/20 * * * *", D(2026, 3, 10, 10, 30), D(2026, 3, 10, 10, 45)),
    ("10-30/10 * * * *", D(2026, 3, 10, 10, 30), D(2026, 3, 10, 11, 10)),
    ("0,30 8,17 * * *", D(2026, 3, 10, 8, 30), D(2026, 3, 10, 17, 0)),
    ("*/7 */5 * * *", D(2026, 3, 10, 23, 59), D(2026, 3, 11, 0, 0)),
    ("30 23 31 12 *", D(2026, 12, 31, 23, 30), D(2027, 12, 31, 23, 30)),
    ("0 0 31 * *", D(2026, 4, 1), D(2026, 5, 31)),
    ("0 0 * FEB-APR/2 *", D(2026, 5, 1), D(2027, 2, 1)),
])
def test_times(expr, after, want):
    assert next_run(expr, after) == want


def test_result_has_no_seconds():
    r = next_run("* * * * *", D(2026, 3, 10, 10, 0, 30, 5))
    assert (r.second, r.microsecond) == (0, 0)


def test_weekday_names_and_case():
    assert next_run("0 9 * * MON-FRI", D(2026, 3, 14, 10, 0)) == D(2026, 3, 16, 9, 0)
    assert next_run("0 9 * * mon-fri", D(2026, 3, 13, 8, 59)) == D(2026, 3, 13, 9, 0)


def test_month_names():
    assert next_run("0 0 1 JAN,jul *", D(2026, 3, 10)) == D(2026, 7, 1)


def test_sunday_is_0_and_7():
    assert next_run("0 0 * * 7", D(2026, 3, 10)) == D(2026, 3, 15)
    assert next_run("0 0 * * SUN", D(2026, 3, 10)) == D(2026, 3, 15)
    assert next_run("0 12 * * 5-7", D(2026, 3, 14, 12, 0)) == D(2026, 3, 15, 12, 0)


def test_both_day_fields_restricted_means_either():
    assert next_run("0 0 13 * FRI", D(2026, 1, 1)) == D(2026, 1, 2)
    assert next_run("0 0 1-7 * MON", D(2026, 3, 10)) == D(2026, 3, 16)


def test_one_day_field_restricted():
    assert next_run("0 0 13 * *", D(2026, 1, 1)) == D(2026, 1, 13)
    assert next_run("0 0 * * 5", D(2026, 2, 6)) == D(2026, 2, 13)


def test_star_step_day_field_is_not_restricted():
    # "*/2" starts with "*", so both day fields must match: the 1st that is Sun, Tue, Thu or Sat.
    assert next_run("0 0 1 * */2", D(2026, 1, 1)) == D(2026, 2, 1)


def test_month_still_must_match_with_either_rule():
    assert next_run("0 0 1 6 MON", D(2026, 1, 1)) == D(2026, 6, 1)
    assert next_run("0 0 2 6 MON", D(2026, 1, 1)) == D(2026, 6, 1)


def test_leap_day():
    assert next_run("0 0 29 2 *", D(2025, 3, 1)) == D(2028, 2, 29)
    assert next_run("0 0 29 2 *", D(2097, 3, 1)) == D(2104, 2, 29)


def test_year_rollover_and_spaces():
    assert next_run("0 0 1 1 *", D(2025, 12, 31, 23, 59)) == D(2026, 1, 1)
    assert next_run("0  0   1 *  *", D(2026, 3, 10)) == D(2026, 4, 1)


def test_shortcuts():
    a = D(2026, 3, 10, 10, 30)
    assert next_run("@yearly", a) == next_run("@annually", a) == D(2027, 1, 1)
    assert next_run("@monthly", a) == D(2026, 4, 1)
    assert next_run("@weekly", a) == D(2026, 3, 15)
    assert next_run("@daily", a) == next_run("@midnight", a) == D(2026, 3, 11)
    assert next_run("@hourly", a) == D(2026, 3, 10, 11, 0)


@pytest.mark.parametrize("expr", [
    "", "* * * *", "* * * * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 0 *",
    "* * * 13 *", "* * * * 8", "5-1 * * * *", "*/0 * * * *", "*/x * * * *", "1,,2 * * * *", "1, * * * *",
    "-1 * * * *", "1-2-3 * * * *", "MON * * * *", "* * * FOO *", "* * * * MONDAY", "@reboot", "@DAILY", "a * * * *",
])
def test_invalid(expr):
    with pytest.raises(ValueError):
        next_run(expr, D(2026, 3, 10))


@pytest.mark.parametrize("expr", ["0 0 30 2 *", "0 0 31 4,6,9,11 *"])
def test_never_matches(expr):
    with pytest.raises(ValueError):
        next_run(expr, D(2026, 3, 10))
