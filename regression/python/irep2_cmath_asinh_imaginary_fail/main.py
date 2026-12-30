import cmath


def asinh_imag(z: complex) -> float:
    return cmath.asinh(z).imag


assert asinh_imag(1j) < 1.5
