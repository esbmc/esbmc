class A:

    def __len__(self) -> int:
        return 1

    def size(self) -> int:
        return len(self)


class B(A):

    def __len__(self) -> int:
        return 2


assert B().size() == 2
