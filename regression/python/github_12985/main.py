def f() -> int:
    n = 0
    y = str(n := n + 1)
    assert y == "1"
    return n


assert f() == 1

k = 5
s = str(k := k * 2)
assert k == 10
assert s == "10"
z = complex(1, 2)
assert str(z) == "(1+2j)"
