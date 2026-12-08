# A decorator defined in a function body is applied, not ignored (#8960):
# one that only chooses what it returns is inlined (#10370).
replace = True


def func():

    def dec(f):
        return other if replace else f

    def other():
        return 7

    @dec
    def inner():
        return 1

    return inner()


assert func() == 7
