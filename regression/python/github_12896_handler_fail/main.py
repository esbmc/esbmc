try:
    from lib import f
except ImportError:

    def f():
        return 1


assert f() == 1
