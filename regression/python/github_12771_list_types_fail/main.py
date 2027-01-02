# A list read ahead of a later element's call keeps its element type (#12771).
xs = [1.0, 2.0]


def bump() -> float:
    global xs
    xs = [5.0, 6.0]
    return 3.0


t = (xs, bump())
x, y = t[0]
assert x + y != 3.0
