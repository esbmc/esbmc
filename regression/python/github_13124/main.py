# #13124: repeating a list display reads its elements as the display ran.
n = 1
xs = [n, (n := 5)] * 2
assert xs == [1, 5, 1, 5] and n == 5

m = 0


def bump() -> int:
    global m
    m = m + 1
    return m


xs = [bump(), bump()] * 2
assert xs == [1, 2, 1, 2] and m == 2
