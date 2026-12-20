import cmath


def magnitudes() -> None:
    d = {"a": complex(3.0, 4.0), "b": complex(0.0, 1.0)}
    assert abs(d["a"]) == 5.0
    assert d["b"].imag == 1.0


d = {"a": complex(1.0, 2.0), "b": complex(1.0, 0.0)}
v = d["a"]
assert v.real == 1.0
assert d["a"].imag == 2.0
assert cmath.phase(d["b"]) == 0.0
magnitudes()
