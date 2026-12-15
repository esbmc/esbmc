import numpy as np

x = nondet_float()
a = np.array([[x, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0],
              [0.0, 0.0, 0.0, 1.0]])
n = np.linalg.norm(a, 2)
