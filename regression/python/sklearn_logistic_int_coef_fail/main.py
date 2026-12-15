import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
# NumPy computes 2**62 * 4 in int64, which wraps to 0.
clf.coef_ = np.array([[4611686018427387904]])
clf.intercept_ = np.array([0])
clf.classes_ = np.array([0, 1])
assert clf.predict([[4]])[0] == 1
