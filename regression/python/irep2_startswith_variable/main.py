def starts(s: str, t: str) -> bool:
    return s.startswith(t)


b: bool = nondet_bool()
if b:
    prefix = "x"
else:
    prefix = "h"
assert starts("hello", prefix) != b
