from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from shop.rules import BuyXGetY, PercentOff, OrderPercentOver

C = Decimal("0.01")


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
    agg = {}
    for it in items:
        if it.sku in agg:
            p, q = agg[it.sku]
            if p != it.unit_price:
                raise ValueError(it.sku)
            agg[it.sku] = (p, q + it.qty)
        else:
            agg[it.sku] = (it.unit_price, it.qty)
    lines = []
    for sku in sorted(agg):
        price, qty = agg[sku]
        paid = qty
        for r in rules:
            if isinstance(r, BuyXGetY) and r.sku == sku:
                paid -= (qty // (r.buy + r.free)) * r.free
        amt = price * paid
        for r in rules:
            if isinstance(r, PercentOff) and r.sku == sku:
                amt = amt * (Decimal(100) - r.percent) / Decimal(100)
        lines.append(Line(sku, qty, amt.quantize(C, ROUND_HALF_UP)))
    sub = sum((l.total for l in lines), Decimal("0")).quantize(C)
    best = None
    for r in rules:
        if isinstance(r, OrderPercentOver) and r.threshold <= sub and (best is None or r.percent > best):
            best = r.percent
    disc = (sub * best / 100).quantize(C, ROUND_HALF_UP) if best is not None else Decimal("0.00")
    return Receipt(lines, sub, disc, (sub - disc).quantize(C))
