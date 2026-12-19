import cmath
import math


def fasor(magnitude, graus):
    return magnitude * cmath.exp(1j * math.radians(graus))


fases = {"Va": fasor(127.0, 0.0)}
for nome, valor in fases.items():
    assert cmath.phase(valor) != 0.0
