# The values imported from `a.b` and `a_b` stay apart (#13061).
from a.b import x
from a_b import x as z

assert x == z
