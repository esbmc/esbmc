l = [1 + 2j]
assert l[0].real == 1.0
assert l[0].imag == 2.0
d = {"a": 3 + 4j}
v = d.get("a")
assert v is not None
assert v.real == 3.0
