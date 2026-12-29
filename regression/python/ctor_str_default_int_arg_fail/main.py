class A:
    def __init__(self, b="Hello"):
        self.b = b


assert A().b == "Hello"
assert A(5).b == "Hello"
