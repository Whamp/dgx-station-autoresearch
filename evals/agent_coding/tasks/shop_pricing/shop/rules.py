from dataclasses import dataclass
from decimal import Decimal


@dataclass(frozen=True)
class BuyXGetY:
    sku: str
    buy: int
    free: int


@dataclass(frozen=True)
class PercentOff:
    sku: str
    percent: Decimal


@dataclass(frozen=True)
class OrderPercentOver:
    threshold: Decimal
    percent: Decimal
