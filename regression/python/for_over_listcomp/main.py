def f(a: list[int]) -> int:
    n = 0
    for x in [v + 1 for v in a]:
        n += x
    return n


m = 0
for x in [i * 2 for i in range(3) if i != 1]:
    m += x
assert m == 4
assert f([1, 2]) == 5
xs = [1, 2]
for x in [y for y in xs]:
    xs.append(x)
assert xs == [1, 2, 1, 2]
