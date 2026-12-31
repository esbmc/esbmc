# An earlier argument's call runs before a later argument's walrus (#12910).
def add(a: int, b: int) -> int:
    return a * 10 + b


x = 1


def read() -> int:
    return x


def local() -> int:
    k = 1

    def held() -> int:
        return k

    return add(held(), (k := 5))


assert add(read(), (x := 5)) == 55
assert local() == 15
