class A:
    pass


class B:
    pass


b = B()
a: A = b
assert isinstance(a, A)
