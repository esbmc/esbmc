import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.0]])
clf.intercept_ = np.array([0.0])
clf.classes_ = np.array([0, 1])

y = clf.predict([[1.0]])
ok = True
try:
    y == [1]
except Exception:
    ok = False
assert not ok
