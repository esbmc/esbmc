def ident(a):
    return a


def get_ident():
    return ident


def f():
    return "a"


assert get_ident()(f())() == "a"
