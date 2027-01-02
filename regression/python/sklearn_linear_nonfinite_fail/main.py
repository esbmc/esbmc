import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([2.0, -1.0])
reg.intercept_ = 0.5

reg.predict([[1.0, float("inf")]])
