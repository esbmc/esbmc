def locate(text: str) -> dict[str, int]:
    return {"at": text.find("b")}


assert locate("ab")["at"] == 1
assert locate("ab") == {"at": 1}
assert locate("a")["at"] == -1
