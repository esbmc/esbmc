from typing import Optional


def handler(x) -> bool:
    return x is None


class F:
    pass


def g(f: Optional[F]) -> bool:
    return handler(f)


assert g(F())
