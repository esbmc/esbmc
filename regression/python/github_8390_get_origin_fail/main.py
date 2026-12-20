from typing import get_args, get_origin


class C:
    pass


assert get_origin(int) is not None
assert get_origin(C) is None
assert get_args(str) == ()
assert len(get_args(C)) == 0
