def outer(replace):
    def alt():
        return 2

    def base():
        return 1

    if replace:
        inner = alt
    else:
        inner = base
    return inner()


assert outer(True) == 2
assert outer(False) == 1
