# Add discount rules to order pricing

The `shop` package prices orders. Implement `price_order(items, rules)` in `shop/pricing.py`. It returns a `Receipt`. Keep `order_total` working. The rule classes are in `shop/rules.py`. Use `Decimal` throughout. Never use floats.

1. **Combine items by SKU** into one line with the summed quantity. If two items with the same SKU have different unit prices, raise `ValueError`.
2. **Line total** for each SKU:
   - `BuyXGetY(sku, buy, free)`: for every complete group of `buy + free` units, `free` units cost nothing.
   - `PercentOff(sku, percent)`: the remaining line amount is reduced by `percent` percent. It is applied after `BuyXGetY` when both apply to the same SKU.
   - Round each line total to cents with `ROUND_HALF_UP`.
3. Receipt lines are sorted by SKU.
4. **Subtotal** is the sum of the rounded line totals.
5. **Order discount**: of all `OrderPercentOver(threshold, percent)` rules with `threshold <= subtotal`, apply only the one with the largest `percent`. The discount is `subtotal * percent / 100`, rounded to cents with `ROUND_HALF_UP`. With no applicable rule, the discount is `Decimal("0.00")`.
6. **Total** is the subtotal minus the discount.

All money values in the receipt have exactly two decimal places.
