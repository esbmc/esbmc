# An operand is read before a comprehension in a later one runs (#13025).
n = 0
vars = 10  # named like the builtin that can rebind any name


def t() -> int:
    global n
    n += 1
    return n


def s() -> str:
    return f"{n}{len([t() for i in range(1)])}"


assert n * vars + len([t() for i in range(1)]) == 1
assert n < sum([t() for i in range(1)])
xs = [n, sum([t() for i in range(1)]), n]
assert xs[0] == 2 and xs[1] == 3 and xs[2] == 3
u = (n, sum([t() for i in range(1)]))
assert u[0] == 3 and u[1] == 4
d = {"a": n, "b": sum([t() for i in range(1)]), "c": n}
assert d["a"] == 4 and d["b"] == 5 and d["c"] == 5
e = {0: sum([t() for i in range(1)]), n: 9}
assert e[6] == 9
assert s() == "61"
k = 0
while n + len([t() for i in range(1)]) < 10:
    k += 1
assert k == 2
