import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.0]])
clf.intercept_ = np.array([0.0])
clf.classes_ = np.array([0, 1])

y = clf.predict([[1.0], [-1.0]])
assert not isinstance(y, list)
assert len(y) == 2
total = 0
for label in y:
    total = total + label
assert total == 1
