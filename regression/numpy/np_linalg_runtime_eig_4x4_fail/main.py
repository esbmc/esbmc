import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 1.0, 0.0, 0.0],
                  [0.0, 2.0, 1.0, 0.0],
                  [0.0, 0.0, 4.0, 1.0],
                  [0.0, 0.0, 0.0, 6.0]])
    w, v = np.linalg.eig(a)
    norm = (v[0][0].real * v[0][0].real +
            v[0][0].imag * v[0][0].imag +
            v[1][0].real * v[1][0].real +
            v[1][0].imag * v[1][0].imag +
            v[2][0].real * v[2][0].real +
            v[2][0].imag * v[2][0].imag +
            v[3][0].real * v[3][0].real +
            v[3][0].imag * v[3][0].imag)
    assert abs(norm - 2.0) < 1e-5
