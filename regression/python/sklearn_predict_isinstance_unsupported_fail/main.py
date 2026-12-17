import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.0]])
clf.intercept_ = np.array([0.0])
clf.classes_ = np.array([0, 1])
# predict returns numpy.int64, which is not int.
assert isinstance(clf.predict([[1.0]])[0], int)
