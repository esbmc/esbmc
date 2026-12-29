# A name that a module held and now holds an object reads the object (#13060).
import lib


class C:

    def abs(self, v: int) -> int:
        return 5


lib = C()
assert lib.abs(1) == 5
