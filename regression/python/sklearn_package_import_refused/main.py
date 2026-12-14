import numpy as np
from sklearn import linear_model

reg = linear_model.LinearRegression()
reg.coef_ = np.array([1.0])
reg.intercept_ = 0.0
assert len(reg.predict([[1.0]])) == 1
