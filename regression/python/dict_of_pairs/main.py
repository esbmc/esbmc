def copy_of(source: dict[int, int]) -> dict[int, int]:
    return dict(source.items())


prices = {1: 2, 3: 4}
copied = copy_of(prices)
copied[5] = 6
assert len(prices) == 2 and len(copied) == 3
assert dict(prices.items()) == prices
assert dict(sorted(prices.items()))[3] == 4
