from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class Line:
    sku: str
    qty: int
    total: Decimal


@dataclass(frozen=True)
class Receipt:
    lines: list
    subtotal: Decimal
    discount: Decimal
    total: Decimal


def order_total(items):
    return sum((i.unit_price * i.qty for i in items), Decimal("0"))


def price_order(items, rules):
    raise NotImplementedError
