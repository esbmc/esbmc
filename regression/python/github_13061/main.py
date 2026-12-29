# A `from` import keeps the number its module held when it ran (#13061).
from lib import X, bump

bump()
assert X == 5
