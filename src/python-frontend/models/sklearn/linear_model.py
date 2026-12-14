# pylint: disable=invalid-name,unused-argument,missing-class-docstring,missing-function-docstring,undefined-variable
# Argument names follow the scikit-learn API (X, y), and fit keeps its
# signature though it only refuses. `nondet_float`, `__ESBMC_assert` and
# `__ESBMC_assume` are ESBMC intrinsics with no Python binding.
"""Inference of scikit-learn 1.7.2 linear models with parameters the program
assigns (coef_, intercept_, classes_); training is not modelled.

As scikit-learn's validate_data does, an empty X, a row of the wrong length
and NaN or infinity in X raise ValueError. LogisticRegression covers binary
models only.

What the model does not cover fails verification with an assertion, which no
except clause catches. predict and decision_function return an object in
place of the NumPy array: len(), indexing and a for loop over it are
modelled; ==, != and its truth value, which NumPy computes elementwise, are
refused; sum(), max() and `in` over it do not terminate. coef_ must hold
floats; LogisticRegression takes integer classes_ and one intercept_, and
LinearRegression a 1-D coef_ and a scalar intercept_, the shapes
scikit-learn gives a single target. A 1-D coef_ or a scalar intercept_ for
LogisticRegression is refused at conversion. A coef_ that is not a NumPy
array, or two instances whose coef_ differ in width, do not terminate.

scikit-learn scores X @ coef_ + intercept_ with BLAS, whose summation order
and use of FMA depend on the library and the CPU. A score is therefore any
double within the rounding error bound of a dot product summed in any order
(Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 3.1),
around the products summed in feature order; it is unconstrained when a sum
in some order could overflow. Each class sums in its own method: the
frontend cannot pass a NumPy row to a function.
"""


def _any_order_score(s: float, a: float, b: float, n: int, exact: bool) -> float:
    """A double that BLAS may compute for d + b, where d is the dot product
    that sums to s in feature order and a is the sum of its products'
    magnitudes. exact says every product has a zero factor: each product is
    then exactly zero, and every order sums to s + b.

    Each product and sum is rounded to nearest, with error at most
    2**-53 relative or 2**-1075 absolute (subnormal). Both s and any BLAS
    result lie within gamma_n * a of the exact dot product, gamma_n =
    n * 2**-53 / (1 - n * 2**-53), and the intercept adds one rounding each.
    (n + 3) * 2**-52 * (a + |b|) covers twice that, the rounding of a and of
    the bound itself; (4n + 4) * 2**-1074 covers the subnormal terms.
    """
    if exact:
        return s + b
    z: float = nondet_float()
    size: float = a + abs(b)
    # Below DBL_MAX / 2, no partial sum in any order overflows.
    if size < 8.98846567431158e307:
        bound: float = (n + 3) * 2.220446049250313e-16 * size + (4 * n + 4) * 5e-324
        t: float = s + b
        __ESBMC_assume(t - bound <= z <= t + bound)
    return z


# The two classes repeat the operators they refuse: the frontend does not
# resolve len() or an operator inherited from a base class.
class _FloatArray:

    def __init__(self, values: list[float]) -> None:
        self._values: list[float] = values

    def __eq__(self, other: object) -> bool:
        __ESBMC_assert(False, "comparing a prediction is not modelled by ESBMC")
        __ESBMC_assume(False)
        return False

    def __ne__(self, other: object) -> bool:
        __ESBMC_assert(False, "comparing a prediction is not modelled by ESBMC")
        __ESBMC_assume(False)
        return False

    def __bool__(self) -> bool:
        __ESBMC_assert(False, "the truth value of a prediction is not modelled by ESBMC")
        __ESBMC_assume(False)
        return False

    def __getitem__(self, i: int) -> float:
        return self._values[i]

    def __len__(self) -> int:
        return len(self._values)


class _IntArray:

    def __init__(self, values: list[int]) -> None:
        self._values: list[int] = values

    def __eq__(self, other: object) -> bool:
        __ESBMC_assert(False, "comparing a prediction is not modelled by ESBMC")
        __ESBMC_assume(False)
        return False

    def __ne__(self, other: object) -> bool:
        __ESBMC_assert(False, "comparing a prediction is not modelled by ESBMC")
        __ESBMC_assume(False)
        return False

    def __bool__(self) -> bool:
        __ESBMC_assert(False, "the truth value of a prediction is not modelled by ESBMC")
        __ESBMC_assume(False)
        return False

    def __getitem__(self, i: int) -> int:
        return self._values[i]

    def __len__(self) -> int:
        return len(self._values)


class LogisticRegression:

    def __init__(self) -> None:
        self.coef_ = None
        self.intercept_ = None
        self.classes_ = None

    def decision_function(self, X: list[list[float]]) -> _FloatArray:
        scores: list[float] = self._scores(X)
        return _FloatArray(scores)

    def _scores(self, X: list[list[float]]) -> list[float]:
        if len(self.classes_) != 2 or len(self.coef_) != 1 or len(self.intercept_) != 1:
            __ESBMC_assert(False, "only binary LogisticRegression is modelled by ESBMC")
            __ESBMC_assume(False)
        # predict returns classes_ through a list[int].
        if not isinstance(self.classes_[0], int):
            __ESBMC_assert(False, "LogisticRegression is modelled with integer classes_")
            __ESBMC_assume(False)
        n: int = len(self.coef_[0])
        if len(X) == 0 or n == 0:
            raise ValueError("X needs at least one sample and one feature")
        # Integer coefficients make NumPy compute in int64, which wraps.
        if not isinstance(self.coef_[0][0], float):
            __ESBMC_assert(False, "LogisticRegression is modelled with float coef_")
            __ESBMC_assume(False)
        scores: list[float] = []
        for row in X:
            if len(row) != n:
                raise ValueError("X has a different number of features than the model")
            s: float = 0.0
            a: float = 0.0
            exact: bool = True
            i: int = 0
            while i < n:
                x: float = row[i]
                # Every comparison with NaN is false; DBL_MAX bounds the finite doubles.
                if not -1.7976931348623157e308 <= x <= 1.7976931348623157e308:
                    raise ValueError("Input X contains NaN or infinity")
                c: float = self.coef_[0][i]
                p: float = c * x
                exact = exact and (c == 0.0 or x == 0.0)
                s = s + p
                a = a + abs(p)
                i = i + 1
            scores.append(_any_order_score(s, a, self.intercept_[0], n, exact))
        return scores

    def predict(self, X: list[list[float]]) -> _IntArray:
        # sklearn/linear_model/_base.py: a score of exactly 0 selects classes_[0].
        # Indexed by len(X): a raise in _scores leaves its returned list with
        # a symbolic length that a for loop cannot bound.
        scores: list[float] = self._scores(X)
        labels: list[int] = []
        k: int = 0
        while k < len(X):
            s: float = scores[k]
            k = k + 1
            if s > 0.0:
                labels.append(self.classes_[1])
            else:
                labels.append(self.classes_[0])
        return _IntArray(labels)

    def fit(self, X: list[list[float]], y: list[int]) -> None:
        __ESBMC_assert(False, "fit is not modelled by ESBMC")
        __ESBMC_assume(False)


class LinearRegression:

    def __init__(self) -> None:
        self.coef_ = None
        self.intercept_ = None

    def predict(self, X: list[list[float]]) -> _FloatArray:
        outputs: list[float] = self._outputs(X)
        return _FloatArray(outputs)

    def _outputs(self, X: list[list[float]]) -> list[float]:
        if not isinstance(self.intercept_, float) and not isinstance(self.intercept_, int):
            __ESBMC_assert(False, "LinearRegression is modelled with a scalar intercept_")
            __ESBMC_assume(False)
        n: int = len(self.coef_)
        if len(X) == 0 or n == 0:
            raise ValueError("X needs at least one sample and one feature")
        # Integer coefficients make NumPy compute in int64, which wraps; a
        # 2-D coef_ is a multi-target model.
        if not isinstance(self.coef_[0], float):
            __ESBMC_assert(False, "LinearRegression is modelled with a 1-D float coef_")
            __ESBMC_assume(False)
        outputs: list[float] = []
        for row in X:
            if len(row) != n:
                raise ValueError("X has a different number of features than the model")
            s: float = 0.0
            a: float = 0.0
            exact: bool = True
            i: int = 0
            while i < n:
                x: float = row[i]
                # Every comparison with NaN is false; DBL_MAX bounds the finite doubles.
                if not -1.7976931348623157e308 <= x <= 1.7976931348623157e308:
                    raise ValueError("Input X contains NaN or infinity")
                c: float = self.coef_[i]
                p: float = c * x
                exact = exact and (c == 0.0 or x == 0.0)
                s = s + p
                a = a + abs(p)
                i = i + 1
            outputs.append(_any_order_score(s, a, self.intercept_, n, exact))
        return outputs

    def fit(self, X: list[list[float]], y: list[float]) -> None:
        __ESBMC_assert(False, "fit is not modelled by ESBMC")
        __ESBMC_assume(False)
