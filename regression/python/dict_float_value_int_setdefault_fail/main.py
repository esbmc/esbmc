prices: dict[str, float] = {"a": 4}
assert prices.setdefault("a", 0.5) != 4
