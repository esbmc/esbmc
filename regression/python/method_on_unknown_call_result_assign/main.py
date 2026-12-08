class A:
    def greet(self):
        return 42


xs = [A]
v = xs[0]().greet()
assert v == 42
