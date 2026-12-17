import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
# NumPy computes 2**62 * 4 in int64, which wraps to 0.
reg.coef_ = np.array([4611686018427387904])
reg.intercept_ = 0
y = reg.predict([[4]])
assert y[0] > 0
