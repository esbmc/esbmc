class A:

    def __getitem__(self, s: slice) -> int:
        if None is s.start:
            return 1
        if s.stop is None:
            return 2
        return 3


a = A()
assert a[:3] == 1
assert a[1:] == 3
assert a[1:3] == 3
