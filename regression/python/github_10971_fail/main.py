def f():
    y = ~True
    return y


assert isinstance(f(), bool)
