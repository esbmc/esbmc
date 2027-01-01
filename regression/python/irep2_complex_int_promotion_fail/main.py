a = 6
b = 3
z = complex(a - b, a * b)
w = complex(a // b, 0)
# What z and w would hold if "-" and "*" were "+", or "//" were "*".
assert z.real == 9.0 or z.imag == 9.0 or w.real == 18.0
