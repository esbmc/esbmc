import numpy as np
from sklearn.linear_model import LogisticRegression

clf = LogisticRegression()
clf.coef_ = np.array([[1.5, -2.0]])
clf.intercept_ = np.array([0.25])
clf.classes_ = np.array([0, 1])


def check(x0: float, x1: float) -> None:
    finite: bool = x0 - x0 == 0.0 and x1 - x1 == 0.0
    try:
        clf.predict([[x0, x1]])
        assert finite
    except ValueError:
        assert not finite


if __name__ == "__main__":
    check(nondet_float(), nondet_float())
