import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([4611686018427387904.0])
reg.intercept_ = 0
y = reg.predict([[4.0]])
assert y[0] > 0
