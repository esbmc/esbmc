from abc import ABC, abstractmethod


class Account(ABC):

    @abstractmethod
    def fee(self) -> int:
        pass

    def cost(self, n: int) -> int:
        return self.fee() * n


class Basic(Account):

    def fee(self) -> int:
        return 2

    def cost(self, n: int) -> int:
        return super().cost(n) + 1


assert Basic().cost(3) != 7
