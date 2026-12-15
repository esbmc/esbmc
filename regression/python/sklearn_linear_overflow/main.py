import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([1e307])
reg.intercept_ = 0.0
y = reg.predict([[1.0]])
assert y[0] > 0.0
