import numpy as np
from sklearn.linear_model import LinearRegression

reg = LinearRegression()
reg.coef_ = np.array([2.0, -1.0])
reg.intercept_ = 0.5


def check(x0: float, x1: float) -> None:
    finite: bool = x0 - x0 == 0.0 and x1 - x1 == 0.0
    try:
        reg.predict([[x0, x1]])
        assert finite
    except ValueError:
        assert not finite


if __name__ == "__main__":
    check(nondet_float(), nondet_float())
