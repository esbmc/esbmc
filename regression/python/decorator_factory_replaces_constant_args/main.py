def make_dec(replace):
    def alt():
        return 42

    def dec(f):
        if replace:
            return alt
        return f
    return dec


@make_dec(True)
def g():
    return "g"


@make_dec(False)
def h():
    return "h"


assert g() == 42
assert h() == "h"
