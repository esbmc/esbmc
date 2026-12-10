import numpy as np

x = nondet_float()
if x >= 1.0 and x <= 2.0:
    a = np.array([[x, 5.0], [1.0, -3.0]])
    s = np.linalg.svd(a, compute_uv=False, hermitian=True)
    assert s[0] < 4.0
