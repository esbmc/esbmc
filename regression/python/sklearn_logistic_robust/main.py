import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.5, -2.0]])
clf.intercept_ = np.array([0.25])
clf.classes_ = np.array([0, 1])


def check(x0: float, x1: float) -> None:
    assert clf.predict([[x0, x1]])[0] == 1


if __name__ == "__main__":
    x0: float = nondet_float()
    x1: float = nondet_float()
    __ESBMC_assume(x0 >= 1.0 and x0 <= 2.0)
    __ESBMC_assume(x1 >= 0.0 and x1 <= 0.5)
    check(x0, x1)
