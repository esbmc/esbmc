# Issue #12706: the check runs in the lambda's body.
f = lambda n: 3 ** n
assert f(34) % 2 == 0
