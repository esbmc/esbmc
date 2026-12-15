import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[0.0]])
# scikit-learn broadcasts two intercepts into two columns and takes the argmax.
clf.intercept_ = np.array([1.0, 0.5])
clf.classes_ = np.array([0, 1])
assert clf.predict([[1.0]])[0] == 1
