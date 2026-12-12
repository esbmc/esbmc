# An or/and whose operands plant a call and share an int type takes the
# guarded result path, which casts a non-bool truth value to bool.
n = 0


def f() -> int:
    global n
    n = n + 1
    return 0


x = 0
v = x or f()
assert v == 0
assert n == 1
y = 5
w = y and f()
assert w == 0
assert n == 2
