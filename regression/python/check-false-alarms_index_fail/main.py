# An IndexError found by incremental BMC, from a nondet list and a nondet bool.
values: list[int] = nondet_list(3)
if nondet_bool() and len(values) == 2:
    last: int = values[2]
