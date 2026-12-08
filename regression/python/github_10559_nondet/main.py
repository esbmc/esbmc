def func(k):
    return lambda x: x + k


k = nondet_int()
x = nondet_int()
y = func(k)
a = y(x)
assert type(a) is type(x)
k2 = nondet_str()
x2 = nondet_str()
y2 = func(k2)
a2 = y2(x2)
assert type(a2) is type(x2)
