import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([1.0])
reg.intercept_ = np.array([100.0])

# scikit-learn gives a single-target model a scalar intercept_.
assert reg.predict([[1.0]])[0] > 100.5
