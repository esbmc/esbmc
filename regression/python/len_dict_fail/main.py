def describe(items: list[int]) -> dict[str, int]:
    return {"size": len(items)}


assert describe([1, 2]) != {"size": 2}
