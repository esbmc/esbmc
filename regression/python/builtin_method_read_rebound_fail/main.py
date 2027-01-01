class Foo:
    pass


x = [1]
x = Foo()
ok = False
try:
    x.append
except AttributeError:
    ok = True
assert not ok
