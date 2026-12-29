import numpy as np
import sklearn.linear_model

reg = sklearn.linear_model.LinearRegression()
reg.coef_ = np.array([1.0])
reg.intercept_ = 0.0
assert len(reg.predict([[1.0]])) == 1
