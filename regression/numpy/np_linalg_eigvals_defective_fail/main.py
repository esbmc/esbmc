import numpy as np

# P J P^-1 for a Jordan block: 2 is a defective double eigenvalue, which
# LAPACK may split by about sqrt(eps), even into a complex pair; 5 is simple.
a = np.array([[2.5, 0.5, -0.5], [-1.5, 3.5, 1.5], [-1.0, 2.0, 3.0]])
w = np.linalg.eigvals(a)
near_two = 0
for k in range(3):
    if abs(w[k].real - 2.0) < 1e-3 and abs(w[k].imag) < 1e-3:
        near_two += 1
assert near_two == 1
