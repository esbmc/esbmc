# pylint: disable=invalid-name,unused-argument,missing-class-docstring,missing-function-docstring
# Argument names follow the scikit-learn API (X, y), and fit keeps its
# signature though it only raises.
"""Inference of scikit-learn 1.7.2 linear models with parameters the program
assigns (coef_, intercept_, classes_); training is not modelled.

Inputs holding NaN or infinity raise ValueError, as scikit-learn's
validate_data does; LogisticRegression covers binary models only.

A score is X @ coef_ + intercept_ as scikit-learn writes it: the products
summed in feature order, then the intercept. A BLAS that sums in another
order may round differently. Each class sums in its own method: the
frontend cannot pass a NumPy row to a function.
"""


class LogisticRegression:

    def __init__(self) -> None:
        self.coef_ = None
        self.intercept_ = None
        self.classes_ = None

    def decision_function(self, X: list[list[float]]) -> list[float]:
        if len(self.classes_) != 2 or len(self.coef_) != 1:
            raise NotImplementedError("only binary LogisticRegression is modelled by ESBMC")
        n: int = len(self.coef_[0])
        scores: list[float] = []
        for row in X:
            if len(row) != n:
                raise ValueError("X has a different number of features than the model")
            x: float = row[0]
            # Every comparison with NaN is false; DBL_MAX bounds the finite doubles.
            if not -1.7976931348623157e308 <= x <= 1.7976931348623157e308:
                raise ValueError("Input X contains NaN or infinity")
            s: float = self.coef_[0][0] * x
            i: int = 1
            while i < n:
                x = row[i]
                if not -1.7976931348623157e308 <= x <= 1.7976931348623157e308:
                    raise ValueError("Input X contains NaN or infinity")
                s = s + self.coef_[0][i] * x
                i = i + 1
            scores.append(s + self.intercept_[0])
        return scores

    def predict(self, X: list[list[float]]) -> list[int]:
        # sklearn/linear_model/_base.py: a score of exactly 0 selects classes_[0].
        # Indexed by len(X): a raise in decision_function leaves its returned
        # list with a symbolic length that a for loop cannot bound.
        scores: list[float] = self.decision_function(X)
        labels: list[int] = []
        k: int = 0
        while k < len(X):
            s: float = scores[k]
            k = k + 1
            if s > 0.0:
                labels.append(self.classes_[1])
            else:
                labels.append(self.classes_[0])
        return labels

    def fit(self, X: list[list[float]], y: list[int]) -> None:
        raise NotImplementedError("fit is not modelled by ESBMC")


class LinearRegression:

    def __init__(self) -> None:
        self.coef_ = None
        self.intercept_ = None

    def predict(self, X: list[list[float]]) -> list[float]:
        n: int = len(self.coef_)
        outputs: list[float] = []
        for row in X:
            if len(row) != n:
                raise ValueError("X has a different number of features than the model")
            x: float = row[0]
            # Every comparison with NaN is false; DBL_MAX bounds the finite doubles.
            if not -1.7976931348623157e308 <= x <= 1.7976931348623157e308:
                raise ValueError("Input X contains NaN or infinity")
            s: float = self.coef_[0] * x
            i: int = 1
            while i < n:
                x = row[i]
                if not -1.7976931348623157e308 <= x <= 1.7976931348623157e308:
                    raise ValueError("Input X contains NaN or infinity")
                s = s + self.coef_[i] * x
                i = i + 1
            outputs.append(s + self.intercept_)
        return outputs

    def fit(self, X: list[list[float]], y: list[float]) -> None:
        raise NotImplementedError("fit is not modelled by ESBMC")
