# Each form of `from` import keeps the value it bound (#13061).
import lib
import pkg.inner as inner
from again import get
from lib import count as first, ratio, name, pair
from lib import items, table, seen, nothing, box, grow, bump
from pkg.inner import *


def nested() -> int:
    from lib import count
    lib.count = 40
    return count


# A mutation reaches the object, which the import shares with the module.
grow()
assert len(items) == 3
assert table["a"] == 7
assert box.v == 7

bump()
raise_level()
inner.limit = 20

assert first == 1
assert get() == 1
assert ratio == 1.5
assert name == "ab"
assert pair[0] == 1
assert items[0] == 1
assert table["a"] == 7
assert len(seen) == 1
assert nothing is None
assert box.v == 7
assert level == 1
assert limit == 10

# An import that runs after the rebinding binds the new value.
assert nested() == 2
assert lib.count == 40
