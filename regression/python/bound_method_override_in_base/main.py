class B:
    def setup(self):
        self.smth = self.func

    def func(self):
        return 42


class A(B):
    def func(self):
        return "a"


a = A()
a.setup()
assert a.smth() == "a"
