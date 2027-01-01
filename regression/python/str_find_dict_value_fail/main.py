def locate(text: str) -> bool:
    return text.find("b") not in {1, 2}


assert locate("ab")
