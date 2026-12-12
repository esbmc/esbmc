from sklearn.linear_model import LogisticRegression
import numpy as np

clf = LogisticRegression()
clf.coef_ = np.array([[1.5, -2.0]])
clf.intercept_ = np.array([0.25])
clf.classes_ = np.array([0, 1])


def check(x0: float, x1: float, x2: float) -> None:
    try:
        clf.predict([[x0, x1, x2]])
        assert False
    except ValueError:
        pass


if __name__ == "__main__":
    check(1.0, 0.0, 3.0)
