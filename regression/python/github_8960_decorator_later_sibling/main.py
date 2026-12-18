# A local decorator choosing a sibling def bound only after the decoration
# point: CPython raises NameError there when it picks the sibling (#8960).
def func(replace):
    def dec(f):
        return other if replace else f

    @dec
    def inner():
        return 1

    def other():
        return 2

    return inner()


assert func(False) == 1
try:
    func(True)
    assert False
except NameError:
    pass
