def f(a: int, b: int) -> int:
    return a % b


print(f(nondet_int(), nondet_int()))
