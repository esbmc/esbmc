import numpy as np
from sklearn.linear_model import LinearRegression


def make() -> LinearRegression:
    reg = LinearRegression()
    reg.coef_ = np.array([2.0])
    reg.intercept_ = 0.0
    return reg


reg = make()
assert reg.predict([[1.0]])[0] < 1.5
