e = ValueError(5)
assert str(e) == "5"

n = 7
t = TypeError(n)
assert str(t) == "7"

r = RuntimeError("a", 2)
assert str(r) == "('a', 2)"

assert str(ValueError(True)) == "True"

k = 4
assert str(ValueError(k + 1)) == "5"
