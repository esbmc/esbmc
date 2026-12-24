# The converter does not convert an import inside a method.
def f():
    return 1


class C:

    def m(self):
        from lib import f
        return f()


assert C().m() == 2
