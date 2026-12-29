class A:
    def greet(self):
        return 42


class B(A):
    def greet(self):
        return "hello"


assert B.__bases__[0]().greet() == 42
