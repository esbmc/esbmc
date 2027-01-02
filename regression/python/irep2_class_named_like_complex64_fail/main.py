class complex64_pair:
    def __init__(self, real: int, imag: int):
        self.real = real
        self.imag = imag


pairs = [complex64_pair(3, 4), complex64_pair(1, 1)]
assert pairs[0].real != 3
