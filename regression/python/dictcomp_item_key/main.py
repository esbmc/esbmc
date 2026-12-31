def index(rows: list[dict[str, int]]) -> None:
    seen = {r["id"]: 1 for r in rows}
    assert 7 in seen


index([{"id": 7}])
