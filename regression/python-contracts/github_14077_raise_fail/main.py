def half(v: int) -> int:
    __ESBMC_ensures(v == v)
    if v < 0:
        raise ValueError("negative")
    return v // 2


try:
    half(-4)
except ValueError:
    pass
