# Issue #10960: a dict item assigned the result of a method defined later in the
# class crashed the frontend.
class F:
    def go(self, attrs: dict[str, str], s: str) -> None:
        attrs[s] = self.mk(s)
        assert attrs[s] == "x"

    def store(self, quoted: dict[str, str], lists: dict[str, list[int]]) -> None:
        quoted["q"] = self.mk_quoted()
        lists["l"] = self.mk_list()
        assert quoted["q"] == "q"
        assert len(lists["l"]) == 1

    def mk(self, identifier: str) -> str:
        return "x"

    def mk_quoted(self) -> "str":
        return "q"

    def mk_list(self) -> list[int]:
        return [1]


F().go({}, "a")
F().store({}, {})
