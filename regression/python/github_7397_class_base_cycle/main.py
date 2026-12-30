# The base of A is the imported X, not the X below that derives from A.
from m import X


class A(X):
    pass


class X(A):
    pass


assert X().val() == 1
