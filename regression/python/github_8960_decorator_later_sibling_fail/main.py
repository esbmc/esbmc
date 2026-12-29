def func(replace):
    def dec(f):
        return other if replace else f

    @dec
    def inner():
        return 1

    def other():
        return 2

    return inner()


assert func(True) == 2
