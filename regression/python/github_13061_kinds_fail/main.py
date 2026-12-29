# An import inside a function keeps the number it bound as well (#13061).
from lib import bump


def nested() -> int:
    from lib import X
    bump()
    return X


assert nested() == 6
