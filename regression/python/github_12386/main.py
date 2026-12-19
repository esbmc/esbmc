import cmath
import math


def fasor(magnitude, graus):
    return magnitude * cmath.exp(1j * math.radians(graus))


def escala(k):
    return k * cmath.sqrt(-1 + 0j)


fases = {"Va": fasor(127.0, 0.0), "Vb": fasor(127.0, 0.0)}
for nome, valor in fases.items():
    assert valor.real == 127.0
    assert cmath.phase(valor) == 0.0
assert escala(2.0).imag == 2.0
