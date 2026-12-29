class Meta(type):

    def __instancecheck__(cls, value: object) -> bool:
        return True


class Anything(metaclass=Meta):
    pass


assert not isinstance(5, Anything)
