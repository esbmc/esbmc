import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([1.0])
reg.intercept_ = 100.0

assert reg.predict([[1.0]])[0] > 100.5
