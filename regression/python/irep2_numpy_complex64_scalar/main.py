import numpy as np

a = np.array([0.1 + 0.2j, 3 + 4j], dtype=np.complex64)
z = a[0]
# NEP 50: a Python number is rounded to the complex64 width to be compared.
assert z == 0.1 + 0.2j
assert z.real == 0.1
assert abs(a[1]) == 5
