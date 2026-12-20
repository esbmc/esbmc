def outer(replace):
    def dec(f):
        if replace:
            return alt
        return f

    def alt():
        return 2

    @dec
    def inner():
        return 1

    return inner()


assert outer(True) == 1
assert outer(False) == 1
