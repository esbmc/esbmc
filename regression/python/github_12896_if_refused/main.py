# Whether `f` is the import or the def depends on the path.
def f():
    return 1


c = nondet_bool()
if c:
    from lib import f

assert f() == 1
