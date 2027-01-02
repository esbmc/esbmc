import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
clf.intercept_ = np.array([0.0, 0.0, 0.0])
clf.classes_ = np.array([0, 1, 2])

ok = True
try:
    clf.predict([[0.5, 2.0]])
except Exception:
    ok = False
assert not ok
