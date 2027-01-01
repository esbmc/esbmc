# #13729: the subclass's `__limit` does not overwrite the base class's one.
class Account:

    def __init__(self) -> None:
        self.__limit = 1

    def limit(self) -> int:
        return self.__limit


class SavingsAccount(Account):

    def __init__(self) -> None:
        super().__init__()
        self.__limit = 2


assert SavingsAccount().limit() == 2
