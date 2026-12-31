def count_a(s):
    n = 0
    for c in s:
        if c == "a":
            n += 1
    return n


def f(x):
    return count_a(x)


a = nondet_str()
__ESBMC_assume(len(a) <= 3)
assert f(a[1:]) <= 2
if len(a) > 0:
    assert f(a[0]) <= 1
