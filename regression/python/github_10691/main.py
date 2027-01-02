def f():
    return "a"


def g():
    return "Hello from g"


flag = nondet_bool()
ls = [[f], g] if flag else [[g]]
a = ls[0]
b = a[0]
c = b()
if flag:
    d = ls[1]()
    assert d == "Hello from g"
if flag:
    assert c == "a"
else:
    assert c == "Hello from g"
