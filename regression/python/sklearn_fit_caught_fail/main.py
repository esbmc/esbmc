import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.5, -2.0]])
clf.intercept_ = np.array([0.25])
clf.classes_ = np.array([0, 1])

ok = True
try:
    clf.fit([[1.0, 0.0], [0.0, 1.0]], [0, 1])
except Exception:
    ok = False
assert not ok
