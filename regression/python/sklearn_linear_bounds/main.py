import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([2.0, -1.0])
reg.intercept_ = 0.5


def check(x0: float, x1: float) -> None:
    outputs = reg.predict([[x0, x1]])
    y = outputs[0]
    assert y >= -1.5 and y <= 4.5


if __name__ == "__main__":
    x0: float = nondet_float()
    x1: float = nondet_float()
    __ESBMC_assume(x0 >= 0.0 and x0 <= 2.0)
    __ESBMC_assume(x1 >= 0.0 and x1 <= 2.0)
    check(x0, x1)
