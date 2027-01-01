# #13729: a class and its subclass keep separate private `__limit` attributes.
class Account:

    def __init__(self) -> None:
        self.__limit = 1

    def limit(self) -> int:
        return self.__limit


class SavingsAccount(Account):

    def __init__(self) -> None:
        super().__init__()
        self.__limit = 2

    def own_limit(self) -> int:
        return self.__limit


s = SavingsAccount()
assert s.limit() == 1
assert s.own_limit() == 2
assert s._Account__limit == 1
assert s._SavingsAccount__limit == 2
