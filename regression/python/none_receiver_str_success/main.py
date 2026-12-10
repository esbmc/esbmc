from typing import Optional


def up(s: Optional[str]) -> str:
    return s.upper()


assert up("ab") == "AB"
