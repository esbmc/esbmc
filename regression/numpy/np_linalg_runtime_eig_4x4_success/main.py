import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 1.0, 0.0, 0.0],
                  [0.0, 2.0, 1.0, 0.0],
                  [0.0, 0.0, 4.0, 1.0],
                  [0.0, 0.0, 0.0, 6.0]])
    w, v = np.linalg.eig(a)
    assert w.shape == (4,) and v.shape == (4, 4)
    assert w.dtype == np.complex128 and v.dtype == np.complex128
    total = w[0] + w[1] + w[2] + w[3]
    assert abs(total.real - (x + 12.0)) < 1e-5
    residual = (a[0][0] * v[0][0] + a[0][1] * v[1][0] +
                a[0][2] * v[2][0] + a[0][3] * v[3][0] -
                w[0] * v[0][0])
    assert abs(residual.real) < 1e-5 and abs(residual.imag) < 1e-5
