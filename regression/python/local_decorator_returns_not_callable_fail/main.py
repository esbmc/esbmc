def outer(replace):
    def dec(f):
        if replace:
            return alt()
        return f

    def alt():
        return 42

    @dec
    def inner():
        return "inner"

    return inner()


assert outer(False) == "inner"
outer(True)
