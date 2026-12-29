import math


def potencia_ativa(v1, v2, x, delta_graus):
    delta = math.radians(delta_graus)
    return v1 * v2 / x * math.sin(delta)


def verificar(a: float):
    if 0.8 <= a <= 1.2:
        assert potencia_ativa(a, 1.0, 0.1, 0.0) == 1.0
