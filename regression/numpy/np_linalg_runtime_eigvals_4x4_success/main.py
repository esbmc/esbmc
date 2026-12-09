import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 1.0, 0.0, 0.0],
                  [0.0, 2.0, 1.0, 0.0],
                  [0.0, 0.0, 4.0, 1.0],
                  [0.0, 0.0, 0.0, 6.0]])
    w = np.linalg.eigvals(a)
    total = w[0] + w[1] + w[2] + w[3]
    determinant = w[0] * w[1] * w[2] * w[3]
    assert abs(total.real - (x + 12.0)) < 1e-5
    assert abs(total.imag) < 1e-5
    assert abs(determinant.real - (48.0 * x)) < 1e-5
    assert abs(determinant.imag) < 1e-5
