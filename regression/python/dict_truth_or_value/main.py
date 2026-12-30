from typing import Optional


def pick(chosen: dict[str, int]) -> int:
    either = chosen or {"z": 3}
    return either["z"]


def pick_optional(chosen: Optional[dict[str, int]]) -> int:
    either = chosen or {"z": 3}
    return either["z"]


assert pick({"z": 5}) == 5
assert pick({}) == 3
assert pick_optional(None) == 3

names = {"z": "p"}
name = names or {"z": "long"}
assert name["z"] == "p"
