import numpy as np

a = np.array([[2.0, 0.0], [0.0, 4.0]])
x = np.linalg.solve(a, np.array([[[2.0, 4.0], [8.0, 12.0]]]))
