prices = {3: 30, 1: 10}
ordered = sorted(prices.items())
assert ordered[0][1] == 10 and ordered[1][0] == 3

last = 40
for item, price in sorted(prices.items(), reverse=True):
    assert price < last
    last = price
assert last == 10
