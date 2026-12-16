def func(k):
    return lambda x: x + k


k = nondet_int()
x = nondet_int()
a = func(k)(x)
assert type(a) is type(x)
