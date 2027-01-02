def add_greeting(cls):
    class NewClass(cls):
        def greet(self):
            return "hello " + str(super().greet())

        def base_value(self):
            return cls.greet(self)
    return NewClass


@add_greeting
class Base:
    def __init__(self, v):
        self.v = v

    def greet(self):
        return self.v


b = Base(3)
assert b.greet() == "hello 3"
assert b.base_value() == 3
assert isinstance(b, Base)
