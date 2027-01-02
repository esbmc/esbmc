def grow(text: str) -> list[str]:
    parts = text.split(",")
    parts.append("c")
    parts.append("d")
    parts.append("e")
    return parts


result = grow("a,b")
assert len(result) == 5
assert result[4] == "d"
