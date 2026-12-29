import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array(
    [[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
clf.intercept_ = np.array([0.0])
clf.classes_ = np.array([0, 1])

# Summed in feature order the score is 1.0; OpenBLAS 0.3.29 returns -4.0.
assert clf.predict(
    [[-1.0, -1.0, 2.0, -2.0, -1e16, -1e16, -1e16, 2.0, 1e16, 1e16, 2.0, 1.0, 1e16, -2.0, 1.0,
      -2.0]])[0] == 1
