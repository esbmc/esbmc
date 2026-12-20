import cmath

assert cmath.sqrt(-1).imag == 1.0
assert cmath.exp(0).real == 1.0
assert cmath.sqrt(4.0).real == 2.0
assert cmath.exp(False).real == 1.0


def phase_of(n: int):
    return cmath.phase(n)


assert phase_of(-1) > 3.0
