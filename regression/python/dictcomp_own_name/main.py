prices = {1: 2, 3: 4}
alias = prices
prices = {k: v + 1 for k, v in prices.items() if v > 2}
assert prices == {3: 5}
assert alias == {1: 2, 3: 4}

squares = {1: 1, 2: 4}
squares = dict([(k, v * v) for k, v in squares.items()])
assert squares == {1: 1, 2: 16}


def look_up(key: int) -> int:
    return squares[key]


names = {1: 7, 2: 8}
squares = {k: look_up(k) for k, v in names.items()}
assert squares[2] == 16
