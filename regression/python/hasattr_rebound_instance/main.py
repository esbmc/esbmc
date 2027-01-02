class Foo:
    pass


x = [1]
x = Foo()
assert not hasattr(x, "append")
