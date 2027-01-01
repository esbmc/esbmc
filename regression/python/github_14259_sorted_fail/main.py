prices = {3: 30, 1: 10}
ordered = sorted(prices.items())
assert ordered[0][1] != 10
