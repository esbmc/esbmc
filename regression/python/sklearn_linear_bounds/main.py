import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([2.0])
reg.intercept_ = 0.5


def check(x0: float) -> None:
    outputs = reg.predict([[x0]])
    y = outputs[0]
    assert y >= 0.4 and y <= 4.6


if __name__ == "__main__":
    x0: float = nondet_float()
    __ESBMC_assume(x0 >= 0.0 and x0 <= 2.0)
    check(x0)
