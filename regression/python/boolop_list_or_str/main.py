res = ["A"]
x = res or "0"
assert x

empty: list[str] = []
y = empty or "0"
assert y == "0"
assert x == res
assert not (x != res)
