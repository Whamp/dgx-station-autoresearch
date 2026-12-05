import pytest
from decimal import Decimal as D
from shop.models import Item
from shop.pricing import price_order, Line
from shop.rules import BuyXGetY, PercentOff, OrderPercentOver


def test_combine_and_sort():
    r = price_order([Item("B", D("1.00"), 1), Item("A", D("2.00"), 1), Item("B", D("1.00"), 2)], [])
    assert r.lines == [Line("A", 1, D("2.00")), Line("B", 3, D("3.00"))]
    assert r.subtotal == D("5.00") and r.discount == D("0.00") and r.total == D("5.00")


def test_price_mismatch():
    with pytest.raises(ValueError):
        price_order([Item("A", D("1.00"), 1), Item("A", D("1.01"), 1)], [])


def test_percent_off_rounding_half_up():
    r = price_order([Item("A", D("0.25"), 1)], [PercentOff("A", D("10"))])
    assert r.lines[0].total == D("0.23")  # 0.225 -> 0.23


def test_both_line_rules():
    r = price_order([Item("A", D("3.00"), 6)], [PercentOff("A", D("50")), BuyXGetY("A", 1, 1)])
    assert r.lines[0].total == D("4.50")


def test_partial_group_no_free():
    r = price_order([Item("A", D("1.00"), 2)], [BuyXGetY("A", 2, 1)])
    assert r.lines[0].total == D("2.00")


def test_order_discount_best_applicable():
    rules = [OrderPercentOver(D("10"), D("5")), OrderPercentOver(D("20"), D("15")), OrderPercentOver(D("100"), D("50"))]
    r = price_order([Item("A", D("20.00"), 1)], rules)
    assert r.discount == D("3.00") and r.total == D("17.00")


def test_order_discount_rounding():
    r = price_order([Item("A", D("10.05"), 1)], [OrderPercentOver(D("0"), D("5"))])
    assert r.discount == D("0.50")  # 0.5025 -> 0.50
    assert r.total == D("9.55")


def test_discount_on_rounded_subtotal():
    r = price_order([Item("A", D("0.25"), 1), Item("B", D("0.25"), 1)],
                    [PercentOff("A", D("10")), PercentOff("B", D("10")), OrderPercentOver(D("0.46"), D("50"))])
    assert r.subtotal == D("0.46")
    assert r.discount == D("0.23")
    assert r.total == D("0.23")


def test_two_decimal_places():
    r = price_order([Item("A", D("2"), 1)], [])
    for v in (r.subtotal, r.discount, r.total, r.lines[0].total):
        assert v.as_tuple().exponent == -2


def test_rule_for_absent_sku_ignored():
    r = price_order([Item("A", D("1.00"), 1)], [PercentOff("Z", D("50")), BuyXGetY("Z", 1, 1)])
    assert r.total == D("1.00")
