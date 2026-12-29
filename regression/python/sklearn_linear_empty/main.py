import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([1.0, 2.0])
reg.intercept_ = 0.0

try:
    reg.predict([])
    assert False
except ValueError:
    pass
