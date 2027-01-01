a = 6
b = 3
z = complex(a - b, a * b)
assert z.real == 3.0
assert z.imag == 18.0
w = complex(a // b, 0)
assert w.real == 2.0
