class Box:

    def put(self, v: int) -> int:
        return v


def put(v: int) -> int:
    return v + 1


a = [1]
a = Box()
ok = False
try:
    a.put(3)
except AttributeError:
    ok = True
assert ok
