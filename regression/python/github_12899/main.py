try:
    from lib import f
except ImportError:
    pass

if True:
    from lib import h

assert f() == 2
assert h() == 4
