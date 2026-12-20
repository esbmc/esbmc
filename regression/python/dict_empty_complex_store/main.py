def make() -> complex:
    return complex(5.0, 6.0)


d = {}
d["a"] = complex(1.0, 2.0)
assert d["a"].real == 1.0
assert d["a"].imag == 2.0

z: complex = complex(3.0, 4.0)
e = {}
e["b"] = z
assert e["b"].imag == 4.0

f = {}
f["c"] = make()
assert f["c"].real == 5.0


def g() -> None:
    h = {}
    h["k"] = complex(7.0, 8.0)
    assert h["k"].imag == 8.0


g()
