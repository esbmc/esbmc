def half(v: int) -> int:
    __ESBMC_requires(v >= 0)
    __ESBMC_ensures(__ESBMC_return_value <= v)
    if v < 0:
        raise ValueError("negative")
    return v // 2


x: int = nondet_int()
if x >= 0:
    half(x)
