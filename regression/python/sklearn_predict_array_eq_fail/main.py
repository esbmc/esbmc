import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.0]])
clf.intercept_ = np.array([0.0])
clf.classes_ = np.array([0, 1])

y = clf.predict([[1.0]])
# NumPy compares elementwise: the result is array([True]).
assert not (y == [0])
