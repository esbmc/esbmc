class A:
    def greet(self):
        return 42


xs = [A]
assert xs[0]().greet() == 42
