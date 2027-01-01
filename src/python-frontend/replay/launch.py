"""Run a program on the inputs of an ESBMC counterexample.

Usage: launch.py RESULT VALUES PROGRAM [BOOLS]

VALUES is the `witness` file pytest_generator writes. BOOLS, a string of 0 and
1, replaces the bools in it. RESULT receives, as JSON, how the program ended and
the inputs it drew.
"""

import builtins
import importlib.util
import json
import os
import re
import runpy
import sys
import traceback
import types

UNSUPPORTED = ("nondet_", "__ESBMC_", "__VERIFIER_")


class ReplayStopped(BaseException):
    """End a run that says nothing about the violation."""


class Inputs:
    """The nondet values of a counterexample, in the order ESBMC recorded them.

    A replay may only confirm, so every value handed out has to be one the call
    can return. A call without a recorded value gets the zero value of its type.
    """

    def __init__(self, recorded, bools=None):
        self.recorded = list(recorded.items())
        if bools is not None:
            self.recorded = [item for item in self.recorded if not isinstance(item[1], bool)]
            self.recorded += [("", bit == "1") for bit in bools]
        self.bool_calls = 0
        self.makers = {}
        self.drawn = []
        self.stopped = None

    def stop(self, reason):
        """Give up, also when the program catches the exception and goes on."""
        self.stopped = self.stopped or reason
        raise ReplayStopped(self.stopped)

    def take(self, kind):
        """The next recorded value of type `kind`, or its zero value."""
        if self.stopped:
            self.stop(self.stopped)
        for index, (name, value) in enumerate(self.recorded):
            if type(value) is kind:  # pylint: disable=unidiomatic-typecheck
                del self.recorded[index]
                break
        else:
            index, name, value = None, "", kind()
        self.bool_calls += kind is bool
        # ESBMC numbers an input that no variable of the program holds.
        if not name or re.fullmatch(r"_.*|(arg|list|dict)\d+", name):
            name = f"nondet_{kind.__name__}()"
        # The program may change a list or a dict it is given.
        self.drawn.append((index, name, value, repr(value)))
        return value

    def give_back(self, value):
        """Undo a draw: `elem_type=nondet_int()` only names a type to ESBMC."""
        if self.drawn and self.drawn[-1][2] is value:
            index, name, *_ = self.drawn.pop()
            if index is not None:
                self.recorded.insert(index, (name, value))

    def scalar(self, kind):
        """The nondet function for a scalar type."""

        def nondet(*_):
            return self.take(kind)

        self.makers[nondet] = kind
        return nondet

    def item_type(self, item):
        """The type that a `elem_type=nondet_int()` or `nondet_int` names."""
        if item is None:
            return int
        if item in self.makers:
            return self.makers[item]
        self.give_back(item)
        return type(item)

    def nondet_list(self, max_size=None, elem_type=None):
        """A recorded list, if the call can return it."""
        if callable(max_size):
            max_size, elem_type = None, max_size
        elem = self.item_type(elem_type)
        value = self.take(list)
        self.check(value, max_size, {type(e) for e in value} <= {elem})
        return value

    def nondet_dict(self, max_size=None, key_type=None, value_type=None):
        """A recorded dict, if the call can return it."""
        if callable(max_size):
            max_size, key_type, value_type = None, max_size, key_type
        value_kind = self.item_type(value_type)
        item = (self.item_type(key_type), value_kind)
        value = self.take(dict)
        self.check(value, max_size, {(type(k), type(v)) for k, v in value.items()} <= {item})
        return value

    def check(self, value, max_size, well_typed):
        """Stop unless a recorded collection is in the domain of its call."""
        if not well_typed or (max_size is not None and len(value) > max_size):
            self.stop("the recorded collection does not fit its nondet call")

    def assume(self, condition):
        """__ESBMC_assume: the counterexample is about runs where it holds."""
        if not condition:
            self.stop("the run leaves the verified path at an assumption")

    def install(self):
        """Define ESBMC's intrinsics as builtins and in the modules it knows."""
        intrinsics = {
            "nondet_list": self.nondet_list,
            "nondet_dict": self.nondet_dict,
            "__ESBMC_assume": self.assume,
            "__VERIFIER_assume": self.assume,
        }
        for kind in (int, bool, float, str):
            nondet = self.scalar(kind)
            intrinsics[f"nondet_{kind.__name__}"] = nondet
            intrinsics[f"__VERIFIER_nondet_{kind.__name__}"] = nondet
        vars(builtins).update(intrinsics)
        for name in ("esbmc", "_sv_verifier"):
            if importlib.util.find_spec(name) is None:
                sys.modules[name] = types.ModuleType(name)
                vars(sys.modules[name]).update(intrinsics)


def describe(error, program):
    """How the program's exception looks from outside."""
    lines = [
        frame.lineno for frame in traceback.extract_tb(error.__traceback__)
        if frame.filename == program
    ]
    text = traceback.format_exception_only(type(error), error)[-1].strip()
    return {
        "exceptions": [cls.__name__ for cls in type(error).__mro__],
        "text": text.splitlines()[0][:200],
        "line": lines[-1] if lines else None,
    }


def raised_by_replay(error):
    """Whether the exception comes from this file or from a missing intrinsic."""
    if isinstance(error, NameError):
        return str(getattr(error, "name", "")).startswith(UNSUPPORTED)
    return traceback.extract_tb(error.__traceback__)[-1].filename == __file__


def run(program, inputs):
    """Run `program` as __main__ and return its exception, if any."""
    sys.argv = [program]
    try:
        runpy.run_path(program, run_name="__main__")
    except SystemExit:
        pass
    except ReplayStopped:
        pass
    except BaseException as error:  # pylint: disable=broad-exception-caught
        ending = describe(error, program)
        if raised_by_replay(error):
            inputs.stopped = inputs.stopped or f"the replay cannot run it: {ending['text']}"
        return ending
    return {}


def main():
    """Run the program and write down how it ended."""
    result, values, program, *bools = sys.argv[1:]
    cases = runpy.run_path(values)["witness"]
    inputs = Inputs(cases[0] if cases else {}, *bools)
    sys.path[0] = os.path.dirname(program)
    inputs.install()
    ending = run(program, inputs)
    ending.update(stopped=inputs.stopped,
                  bool_calls=inputs.bool_calls,
                  inputs=[f"{name} = {text}" for _, name, _, text in inputs.drawn])
    with open(result, "w", encoding="utf-8") as file:
        json.dump(ending, file)
    # Do not wait for the program's threads.
    os._exit(0)


main()
