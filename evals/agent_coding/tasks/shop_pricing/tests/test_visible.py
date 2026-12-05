from decimal import Decimal as D
from shop.models import Item
from shop.pricing import price_order, order_total
from shop.rules import BuyXGetY


def test_no_rules():
    r = price_order([Item("A", D("2.50"), 2)], [])
    assert r.total == D("5.00")


def test_buy2_get1():
    r = price_order([Item("A", D("1.00"), 7)], [BuyXGetY("A", 2, 1)])
    assert r.lines[0].total == D("5.00")


def test_order_total_still_works():
    assert order_total([Item("A", D("1.10"), 3)]) == D("3.30")
