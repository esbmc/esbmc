import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([1e308])
reg.intercept_ = 0.0
# The score overflows to inf.
y = reg.predict([[10.0]])
assert y[0] < 0.0
