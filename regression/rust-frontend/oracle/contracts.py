"""Rewrites the contract clauses of a fixture, for rustc and for Kani.

A clause is a line of its own at the start of a function:
`esbmc::requires(|| ...);` or `esbmc::ensures(|result: &T| ...);`. Every rewrite
keeps the line numbers."""

import re

FN = re.compile(r"^( *)(?:pub )?fn (\w+)\(([^)]*)\)", re.M)
CLAUSE = re.compile(r"^( *)esbmc::(requires|ensures)\((.*)\);$", re.M)
MESSAGES = ("contract requires", "contract ensures")
ABSTRACTED = "esbmc-oracle: abstracted"


def named(flags, option):
    """The functions that `option` names in `flags`, without the crate."""
    return {value.removeprefix("rust::") for name, value in zip(flags, flags[1:]) if name == option}


def check_result(body):
    """`body` with what follows its clauses in a closure, whose result they check.
    A parameter is copied into the closure, so that a clause reads what was passed,
    unless one is a `&mut`, which the clause reads after the call."""
    clauses = list(CLAUSE.finditer(body))
    posts = [c for c in clauses if c[2] == "ensures"]
    end = re.search(rf"^{clauses[0][1][4:]}\}}", body[clauses[-1].end():], re.M)
    end = clauses[-1].end() + end.start() if end else len(body) - len(clauses[0][1][4:]) - 1
    rest = body[clauses[-1].end():end]
    by_value = "&mut" not in FN.match(body)[3]
    names = iter(f"esbmc_post_{i}" if by_value else c[3] for i, c in enumerate(posts))
    checks = "".join(f"esbmc::ensured({name}, &esbmc_result); " for name in names)
    numbers = iter(range(len(posts)))

    def place(c):
        if c[2] == "requires":
            return f"esbmc::assume(({c[3]})());"
        return f"let esbmc_post_{next(numbers)} = {c[3]};" if by_value else ""

    if posts:
        move = "move " if by_value else ""
        rest = f"let esbmc_result = ({move}|| {{{rest}}})(); {checks}esbmc_result "
    return CLAUSE.sub(place, body[:clauses[-1].end()]) + rest + body[end:]


class Contracts:
    """The functions of a fixture that have a contract, and how ESBMC uses each."""

    def __init__(self, text, flags):
        self.text = text
        enforced = named(flags, "--enforce-contract")
        replaced = named(flags, "--replace-call-with-contract")
        self.enforced, self.replaced = [], []
        # Where the functions are, which rustc names for a call through a pointer.
        self.lines = {text.count("\n", 0, start) + 1 for _, start, _, _ in self.functions()}
        if not enforced and not replaced:
            return
        for name, _, _, clauses in self.functions():
            if clauses and enforced & {name, "*"}:
                self.enforced.append(name)
            if clauses and replaced & {name, "*"}:
                self.replaced.append(name)

    def __bool__(self):
        return bool(self.enforced or self.replaced)

    def functions(self):
        """Name, start, end and clauses of each function; it ends at the first
        line that closes a brace at its indentation."""
        for fn in FN.finditer(self.text):
            end = self.text.index(f"\n{fn[1]}}}", fn.start()) + 1 + len(fn[1])
            clauses = list(CLAUSE.finditer(self.text, fn.start(), end))
            yield fn[2], fn.start(), end, clauses

    def rewrite(self, edit):
        """The text with `edit(name, function, clauses)` for each function."""
        pieces, at = [], 0
        for name, start, end, clauses in self.functions():
            if clauses:
                pieces += [self.text[at:start], edit(name, self.text[start:end])]
                at = end
        return "".join(pieces) + self.text[at:]

    def native(self):
        """Checks each clause where ESBMC does: for an enforced function, a false
        precondition ends the run as an `assume` does, and the result is checked on
        return; for a replaced one, the precondition is checked at the call. The
        body runs in both cases."""

        def edit(name, body):
            if name in self.replaced:
                body = CLAUSE.sub(
                    lambda c: "" if c[2] == "ensures" else
                    f"esbmc::required(std::panic::Location::caller(), {c[3]});", body)
                return "#[track_caller] " + body
            return check_result(body) if name in self.enforced else body

        return self.rewrite(edit)

    def kani(self, target):
        """`main` as Kani's proof of the contract of `target` or, without one, as a
        proof that uses the contracts of the replaced functions."""
        used = [target] if target else self.replaced
        proofs = ""

        def edit(name, body):
            nonlocal proofs
            clauses = list(CLAUSE.finditer(body))
            body = CLAUSE.sub("", body)
            if name not in used:
                return body
            if not target:
                # Kani replaces only a function that has a proof of its contract.
                args = ", ".join("kani::any()" for _ in re.findall(r"\w+:", FN.match(body)[3]))
                proofs += (f"\n#[kani::proof_for_contract({name})] "
                           f"fn prove_{name}() {{ {name}({args}); }}")
            attributes = "".join(f"#[kani::{c[2]}({c[3].removeprefix('|| ')})] " for c in clauses)
            return attributes + body

        text = self.rewrite(edit) + proofs
        if target:
            return text, f"#[kani::proof_for_contract({target})]"
        stubs = " ".join(f"#[kani::stub_verified({name})]" for name in used)
        return text, f"#[kani::proof] {stubs}"
