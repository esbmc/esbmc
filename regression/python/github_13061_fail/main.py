# A `from` import does not see its module rebind the number (#13061).
from lib import X, bump

bump()
assert X == 6
