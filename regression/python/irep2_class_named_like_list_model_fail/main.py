class My__ESBMC_PyListObj:
    def pop(self) -> int:
        return 7


class Box:
    def __init__(self) -> None:
        self.m: My__ESBMC_PyListObj = My__ESBMC_PyListObj()


b = Box()
assert b.m.pop() == 8
