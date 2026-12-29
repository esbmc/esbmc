import numpy as np

# 2 is a defective double eigenvalue, whose eigenvectors span only (1, 0, 1):
# LAPACK returns two nearly equal, dependent columns for it.
a = np.array([[2.5, 0.5, -0.5], [-1.5, 3.5, 1.5], [-1.0, 2.0, 3.0]])
w, v = np.linalg.eig(a)
for k in range(3):
    if abs(w[k].real - 2.0) < 1e-3:
        assert abs(v[1][k].real) < 1e-3 and abs(v[1][k].imag) < 1e-3
        assert abs(v[0][k].real - v[2][k].real) < 1e-3
        assert abs(v[0][k].imag - v[2][k].imag) < 1e-3
    else:
        assert abs(v[0][k].real) < 1e-3 and v[0][k].imag == 0.0
        assert abs(v[1][k].real - v[2][k].real) < 1e-3
# The vectors of a complex pair are exact conjugates.
for k in range(2):
    if w[k].imag > 0:
        assert v[2][k + 1].imag == -v[2][k].imag
