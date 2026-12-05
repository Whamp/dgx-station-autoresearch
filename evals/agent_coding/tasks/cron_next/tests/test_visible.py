from datetime import datetime

from cron import next_run


def test_every_minute():
    assert next_run("* * * * *", datetime(2026, 3, 10, 12, 0)) == datetime(2026, 3, 10, 12, 1)


def test_daily_at_nine():
    assert next_run("0 9 * * *", datetime(2026, 3, 10, 12, 0)) == datetime(2026, 3, 11, 9, 0)
