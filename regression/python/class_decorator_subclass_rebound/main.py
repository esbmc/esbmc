def add(cls):
    class NewClass(cls):
        @classmethod
        def make(cls):
            return cls()
    return NewClass


@add
class Base:
    pass


assert isinstance(Base.make(), Base)
