import math


def potencia_reativa(vrms, irms, fp):
    angulo = math.acos(fp)
    return vrms * irms * math.sin(angulo)


def triangulo(vrms, irms, fp):
    p = vrms * irms * fp
    q = potencia_reativa(vrms, irms, fp)
    return p, q


def main():
    casos = [(220, 10, 0.8), (127, 5, 0.95)]
    for v, i, fp in casos:
        p, q = triangulo(v, i, fp)
        assert p < 0.0


main()
