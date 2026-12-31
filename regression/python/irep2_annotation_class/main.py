from typing import Optional


class A:
    pass


b = A()
a: A = b
c: Optional[A] = None
c = A()
assert isinstance(a, A) and isinstance(c, A)
