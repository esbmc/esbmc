# A list on the left keeps its element types (#12912).
class A:

    def __add__(self, o: int) -> int:
        return 2


a = A()
xs = [1.5, 2.5]
ys = xs + [a + 0]
assert ys[0] == 1.5
