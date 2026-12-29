# An operator method on the right is a call too (#12912).
n = 1


class A:

    def __add__(self, o: int) -> int:
        global n
        n = n + 1
        return 0


a = A()
assert (n, 0) == (2, a + 0)
assert n == (2, a + 0)[0]
