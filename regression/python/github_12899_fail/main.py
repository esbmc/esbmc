try:
    from lib import f
except ImportError:
    pass

assert f() == 3
