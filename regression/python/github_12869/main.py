x = 1
del x
x = 2
assert x == 2


def g():
    y = 1
    del y
    y = 3
    return y


assert g() == 3

z = 1
del z
try:
    print(z)
except NameError:
    z = 4
assert z == 4
