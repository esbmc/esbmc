import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
# A 2-D coef_ is a multi-target model: predict returns one row per sample.
reg.coef_ = np.array([[2.0]])
reg.intercept_ = 0.0
y = reg.predict([[1.0]])
assert isinstance(y[0], float)
