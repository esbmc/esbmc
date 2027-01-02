import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.0]])
clf.intercept_ = np.array([0.0])
clf.classes_ = np.array([0, 1])
# A score of exactly 0 selects classes_[0].
assert clf.predict([[0.0]])[0] == 0
assert clf.decision_function([[0.0]])[0] == 0.0
