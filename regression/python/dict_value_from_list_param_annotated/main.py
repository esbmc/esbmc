# The value type of a dict read out of a list parameter comes from the
# parameter's list[dict[K, V]] annotation.
def f(data: list[dict[str, int]]) -> int:
    return data[1]["c"]


assert f([{"c": 2}, {"c": 1}]) == 1
