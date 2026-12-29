# #13183: `f as h` binds h; a later `g as f` makes f call g.
from a import f as h, g as f

assert f(3) != 4
