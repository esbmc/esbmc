def z_resistor(r):
    return complex(r, 0.0)


def verificar(a: float):
    if 1.0 <= a <= 1000.0:
        assert z_resistor(a).real == a
        assert z_resistor(a).imag == 0.0
