#!/usr/bin/env python3
"""Self-test. Run: python3 scripts/competitions/svcomp/test_esbmc_wrapper.py"""

import argparse
import contextlib
import io
import shlex
import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

_spec = importlib.util.spec_from_file_location(
    "esbmc_wrapper", os.path.join(os.path.dirname(__file__), "esbmc-wrapper.py"))
wrapper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(wrapper)

# Since esbmc/esbmc#7064 every run ends with a table naming every property,
# including the ones it never checked. Shaped like that output.
REACH_WITH_UNCHECKED_UNWINDING = """
Violated property:
  file main.c line 22 column 51 function __VERIFIER_assert
  error label
  0

** Results:
main.c, function __VERIFIER_assert
  FAILED       [__VERIFIER_assert.assertion.1]  line 22  error label
main.c, function main
  NOT CHECKED  [main.assertion.1]               line 42  unwinding assertion loop 3

** 1 of 2 properties failed, 1 not checked

VERIFICATION FAILED
"""

VIOLATED_UNWINDING = """
Violated property:
  file main.c line 42 column 3 function main
  unwinding assertion loop 3

** Results:
main.c, function main
  FAILED       [main.assertion.1]  line 42  unwinding assertion loop 3

** 1 of 1 properties failed

VERIFICATION FAILED
"""

FREE_WITH_UNCHECKED_LEAK = """
Violated property:
  file main.c line 884 column 3 function bad
  dereference failure: invalid pointer freed
  CWE: CWE-415, CWE-416

** Results:
main.c, function bad
  FAILED       [bad.invalid-pointer-freed.1]  line 884  dereference failure: invalid ptr freed
main.c, function main
  NOT CHECKED  [main.memory-leak.1]           line 914  dereference failure: forgotten memory: dyn_1

** 1 of 2 properties failed, 1 not checked

VERIFICATION FAILED
"""

FREE_NON_ZERO_OFFSET = """
Violated property:
  file main.c line 12 column 3 function main
  Operand of free must have zero pointer offset

VERIFICATION FAILED
"""

DEREF_THEN_LEAK = """
Violated property:
  file main.c line 9 column 3 function main
  dereference failure: invalidated dynamic object
  CWE: CWE-416

** Results:
main.c, function main
  FAILED       [main.invalidated-dynamic-object.1]  line  9  dereference failure: invalidated dynamic object
  FAILED       [main.memory-leak.1]                 line 11  dereference failure: forgotten memory: dynamic_2_value

** 2 of 2 properties failed

VERIFICATION FAILED
"""

DEREF_THEN_BAD_FREE = """
Violated property:
  file main.c line 9 column 3 function detach
  dereference failure: invalid pointer
  CWE: CWE-416, CWE-822, CWE-824, CWE-908

** Results:
main.c, function detach
  FAILED       [detach.invalid-pointer-dereference.1]  line  9  dereference failure: invalid pointer
  FAILED       [detach.invalid-pointer-freed.1]        line 12  dereference failure: invalid pointer freed

** 2 of 2 properties failed

VERIFICATION FAILED
"""

FREE_THEN_DEREF = """
Violated property:
  file main.c line 11 column 3 function main
  dereference failure: free() of non-dynamic memory
  CWE: CWE-590, CWE-761

** Results:
main.c, function main
  FAILED       [main.free-non-dynamic-memory.1]          line 11  dereference failure: free() of non-dynamic memory
  FAILED       [main.expired-pointer-dereference.1]      line 11  dereference failure: accessed expired variable pointer `buf'

** 2 of 2 properties failed

VERIFICATION FAILED
"""

UNLISTED_DEREF_COMMENT = """
Violated property:
  file main.c line 6368 column 5 function attach
  dereference failure: Data object accessed with code type

VERIFICATION FAILED
"""

# Python track outputs, captured from ESBMC 8.5.0 runs over programs built on
# sv-benchmarks' python/_sv_verifier.py nondet module.

PY_ZERODIVISION = """
Violated property:
  file p_zerodiv.py line 5 column 12 function main
  uncaught exception: ZeroDivisionError
  !(c:@__ESBMC_exc_thrown && c:@__ESBMC_exc_typeid == 16)

** Results:
p_zerodiv.py
  NOT CHECKED  [global.assertion.1]       line 0  uncaught exception
  NOT CHECKED  [global.assertion.2]       line 0  uncaught exception: IndexError
  NOT CHECKED  [global.assertion.3]       line 0  uncaught exception: ValueError
p_zerodiv.py, function main
  NOT CHECKED  [main.division-by-zero.1]  line 5  division by zero
  FAILED       [main.assertion.1]         line 5  uncaught exception: ZeroDivisionError

** 1 of 5 properties failed, 4 not checked

VERIFICATION FAILED
"""

PY_INDEXERROR = """
Violated property:
  file p_index.py line 6 column 12 function main
  uncaught exception: IndexError
  !(c:@__ESBMC_exc_thrown && c:@__ESBMC_exc_typeid == 14)

** Results:
p_index.py, function main
  FAILED       [main.assertion.1]  line 6  uncaught exception: IndexError

** 1 of 4 properties failed, 3 not checked

VERIFICATION FAILED
"""

PY_TYPEERROR = """
Violated property:
  file p_type.py line 5 column 8 function main
  uncaught exception: TypeError

** Results:
p_type.py, function main
  FAILED       [main.assertion.1]  line 5  uncaught exception: TypeError

** 1 of 5 properties failed, 4 not checked

VERIFICATION FAILED
"""

PY_ASSERTION = """
Violated property:
  file p_assert2.py line 5 column 4 function main
  assertion x != 3
  x != 3

** Results:
p_assert2.py, function main
  FAILED       [main.assertion.1]  line 5  assertion x != 3

** 1 of 1 properties failed

VERIFICATION FAILED
"""

# ValueError is in no property of the Python track, so no run that escapes one
# says anything about any of the four properties.
PY_VALUEERROR = """
Violated property:
  file p_raise_value.py line 6 column 8 function main
  uncaught exception: ValueError

** Results:
p_raise_value.py, function main
  FAILED       [main.assertion.1]  line 6  uncaught exception: ValueError

** 1 of 4 properties failed, 3 not checked

VERIFICATION FAILED
"""

# ESBMC's own list model failing internally on a correct program: the comment
# carries no exception type, exactly like `raise AssertionError(msg)` does.
# Reporting this as an assertion violation is the -16 answer of esbmc #7628's
# sibling on bm_fannkuch_det.py.
PY_MODEL_FAILURE = """
Violated property:
  file list.c line 108 column 3 function __ESBMC_list_size
  TypeError: object of this type has no len()

** Results:
list.c, function __ESBMC_list_size
  FAILED       [__ESBMC_list_size.assertion.1]  line 108  TypeError: object of this type has no len()

** 1 of 3 properties failed, 2 not checked

VERIFICATION FAILED
"""

# The trace prints the program's own output unindented, between states.
PROGRAM_PRINTS_BEFORE_LEAK = """
[Counterexample]


State 2 file main.c line 5 column 3 function main thread 0
----------------------------------------------------
  p = 0
{}


State 5 file main.c line 14 column 1 function main thread 0
----------------------------------------------------
Violated property:
  file main.c line 14 column 1 function main
  dereference failure: forgotten memory: dynamic_1_array
  CWE: CWE-401


** Results:
main.c, function main
  FAILED       [main.memory-leak.1]  line  14  dereference failure: forgotten memory: dynamic_1_array

** 1 of 1 properties failed

VERIFICATION FAILED
"""

# A violation inside a libc model names the caller's call site (#11264).
MODEL_DEREF_WITH_CALL_SITE = """
Violated property:
  file /esbmc-vfs/libc/library/string.c line 397 column 5 function __memset_impl
  called from file main.c line 7 column 3 function clear_state
  dereference failure: array bounds violated: heap object
  CWE: CWE-122, CWE-125, CWE-129, CWE-131, CWE-193, CWE-787


VERIFICATION FAILED
"""

ESBMC_OUT_OF_MEMORY = """
Starting Bounded Model Checking
ERROR: Out of memory

"""


class ParseResultTest(unittest.TestCase):
    def verdict(self, output, prop):
        return wrapper.get_result_string(wrapper.parse_result(output, prop))

    def test_unchecked_unwinding_row_does_not_mask_a_violation(self):
        # Regression: matching the whole output read the NOT CHECKED row and
        # reported Unknown for ~2300 tasks of the 30s run.
        self.assertEqual(
            self.verdict(REACH_WITH_UNCHECKED_UNWINDING, wrapper.Property.reach),
            "FALSE_REACH")

    def test_violated_unwinding_assertion_is_still_inconclusive(self):
        self.assertEqual(
            self.verdict(VIOLATED_UNWINDING, wrapper.Property.reach), "Unknown")

    def test_unchecked_leak_row_does_not_win_over_the_violated_free(self):
        self.assertEqual(
            self.verdict(FREE_WITH_UNCHECKED_LEAK, wrapper.Property.memory),
            "FALSE_FREE")

    def test_free_offset_is_reachable(self):
        self.assertEqual(
            self.verdict(FREE_NON_ZERO_OFFSET, wrapper.Property.memory),
            "FALSE_FREE")

    def test_deref_comment_outside_the_list_still_falsifies(self):
        self.assertEqual(
            self.verdict(UNLISTED_DEREF_COMMENT, wrapper.Property.memory),
            "FALSE_DEREF")

    # The model goes on past its first violation and fails later claims too
    # (#9895), shaped like the ldv-linux-3.4-simple and Juliet CWE590 logs.
    def test_a_leak_after_the_violated_deref_does_not_decide(self):
        self.assertEqual(
            self.verdict(DEREF_THEN_LEAK, wrapper.Property.memory),
            "FALSE_DEREF")

    def test_a_leak_violated_first_still_decides(self):
        output = DEREF_THEN_LEAK.replace(
            "line 9 column 3 function main\n  dereference failure: invalidated dynamic object",
            "line 11 column 1 function main\n  dereference failure: forgotten memory: dynamic_2_value")
        self.assertEqual(
            self.verdict(output, wrapper.Property.memory), "FALSE_MEMTRACK")

    def test_a_bad_free_after_the_violated_deref_does_not_decide(self):
        self.assertEqual(
            self.verdict(DEREF_THEN_BAD_FREE, wrapper.Property.memory),
            "FALSE_DEREF")

    def test_a_deref_failing_with_the_violated_free_does_not_decide(self):
        self.assertEqual(
            self.verdict(FREE_THEN_DEREF, wrapper.Property.memory),
            "FALSE_FREE")

    def test_program_output_in_the_counterexample_is_not_an_esbmc_error(self):
        # esbmc/esbmc#9890: sv-benchmarks memsafety-cve/cups.i prints this.
        for printed in ("Out of memory", "ERROR: Out of memory", "ERROR: Timed out"):
            with self.subTest(printed=printed):
                self.assertEqual(
                    self.verdict(PROGRAM_PRINTS_BEFORE_LEAK.format(printed),
                                 wrapper.Property.memory),
                    "FALSE_MEMTRACK")

    def test_program_printing_successful_does_not_prove_the_task(self):
        # A free violation decides nothing for memcleanup, so the only
        # SUCCESSFUL left in the output is the program's.
        output = "[Counterexample]\nVERIFICATION SUCCESSFUL\n" + FREE_WITH_UNCHECKED_LEAK
        self.assertEqual(self.verdict(output, wrapper.Property.memcleanup), "Unknown")

    def test_violated_comment_naming_an_esbmc_error_still_falsifies(self):
        output = REACH_WITH_UNCHECKED_UNWINDING.replace(
            "error label", 'assertion !"Out of memory" && !"Timed out"')
        self.assertEqual(self.verdict(output, wrapper.Property.reach), "FALSE_REACH")

    def test_esbmc_out_of_memory_is_unknown(self):
        self.assertEqual(
            self.verdict(ESBMC_OUT_OF_MEMORY, wrapper.Property.memory), "Unknown")

    # Under k-induction a step that runs out of memory is unknown and the next
    # k is tried, so a later step can still decide the task.
    OOM_AT_EARLIER_K = ("Checking base case, k = 1\n" + ESBMC_OUT_OF_MEMORY +
                        "Checking base case, k = 3\n")

    def test_a_proof_after_an_earlier_out_of_memory_is_true(self):
        self.assertEqual(
            self.verdict(self.OOM_AT_EARLIER_K + "VERIFICATION SUCCESSFUL\n",
                         wrapper.Property.py_assertion), "TRUE")

    def test_a_violation_after_an_earlier_out_of_memory_is_false(self):
        self.assertEqual(
            self.verdict(self.OOM_AT_EARLIER_K + PY_ASSERTION, wrapper.Property.py_assertion),
            "FALSE")

    def test_a_run_out_of_memory_without_a_verdict_is_a_memory_out(self):
        self.assertEqual(
            wrapper.parse_result(self.OOM_AT_EARLIER_K, wrapper.Property.py_assertion),
            wrapper.Result.err_memout)

    def test_a_timeout_after_an_out_of_memory_is_a_timeout(self):
        self.assertEqual(
            self.verdict(self.OOM_AT_EARLIER_K + "ERROR: Timed out\n", wrapper.Property.py_assertion),
            "Timed out")

    def test_esbmc_timeout_after_a_counterexample_is_a_timeout(self):
        self.assertEqual(
            self.verdict(PROGRAM_PRINTS_BEFORE_LEAK.format("") + "ERROR: Timed out\n",
                         wrapper.Property.memory),
            "Timed out")

    def test_successful_run_is_unaffected(self):
        self.assertEqual(
            self.verdict("** 0 of 3 properties failed, 3 passed\n"
                         "VERIFICATION SUCCESSFUL\n", wrapper.Property.reach),
            "TRUE")



class AbnormalExitTest(unittest.TestCase):
    """benchexec counts a run that prints "Unknown" as unknown, so a crash
    must print something else to be seen as an error (#8097)."""

    def setUp(self):
        self.saved_args = wrapper.args
        wrapper.args = argparse.Namespace(dry_run=False)

    def tearDown(self):
        wrapper.args = self.saved_args

    def verdict(self, script):
        output = wrapper.do_exec("sh -c " + shlex.quote(script)).decode()
        return wrapper.get_result_string(wrapper.parse_result(output, wrapper.Property.reach))

    def test_a_run_killed_by_a_signal_is_an_error(self):
        self.assertEqual(self.verdict("echo Starting; kill -ABRT $$"), "ERROR")

    def test_an_uncaught_exception_is_an_error(self):
        self.assertEqual(
            self.verdict("echo 'ERROR: uncaught exception [x]: y'; exit 70"), "ERROR")

    def test_a_crash_after_a_verdict_keeps_the_verdict(self):
        self.assertEqual(self.verdict("echo 'VERIFICATION SUCCESSFUL'; kill -SEGV $$"), "TRUE")

    def test_a_crash_after_an_out_of_memory_is_a_memory_out(self):
        self.assertEqual(self.verdict("echo 'ERROR: Out of memory'; kill -ABRT $$"), "Unknown")

    def test_a_normal_exit_without_a_verdict_is_unknown(self):
        self.assertEqual(self.verdict("echo 'VERIFICATION UNKNOWN'; exit 6"), "Unknown")


class EchoTest(unittest.TestCase):
    """benchexec reads FALSE, TRUE or DONE on any output line as the verdict,
    so echoing ESBMC's quote of a witness invariant must not carry them
    (#10643)."""

    INVARIANT = ("Injecting loop invariant at line 5: "
                 "0 <= i && i <= 10 && STATIC_CONST_FALSE == 0")

    def setUp(self):
        self.saved_args = wrapper.args
        wrapper.args = argparse.Namespace(dry_run=False)

    def tearDown(self):
        wrapper.args = self.saved_args

    def echoed(self, script):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            output = wrapper.run("sh -c " + shlex.quote(script)).decode()
        return output, printed.getvalue()

    def test_quoted_source_does_not_carry_a_verdict_word(self):
        output, printed = self.echoed(
            f"echo '{self.INVARIANT}'; echo 'TRUE DONE FALSE_DEREF'; "
            "echo 'VERIFICATION SUCCESSFUL'")
        for word in ("FALSE", "TRUE", "DONE"):
            self.assertNotIn(word, printed)
        self.assertIn("STATIC_CONST_false == 0", printed)
        self.assertEqual(
            wrapper.get_result_string(wrapper.parse_result(output, wrapper.Property.reach)),
            "TRUE")

    def test_the_parsed_output_is_unchanged(self):
        output, _ = self.echoed(f"echo '{self.INVARIANT}'")
        self.assertEqual(output, self.INVARIANT + "\n")

    def test_a_long_output_is_cut_and_still_parsed_in_full(self):
        output, printed = self.echoed(
            "echo 'VERIFICATION FAILED'; yes '│ line' | head -n 200000; echo last")
        self.assertIn("VERIFICATION FAILED", output)
        self.assertLess(len(printed.encode()), wrapper.MAX_ECHO + 1000)
        self.assertIn("bytes of ESBMC output omitted", printed)
        self.assertTrue(printed.endswith("last\n\n"))

# The scalar model's own TypeError on `r + 1`, where `r` is an int on one path
# and a str on the other.
PY_MODEL_TYPEERROR = """
Violated property:
  file scalar.c line 218 column 3 function __python_scalar_add_num
  TypeError: unsupported operand type(s) for +
  (_Bool)tagged && (_Bool)type_matches


** Results:
scalar.c, function __python_scalar_add_num
  FAILED       [__python_scalar_add_num.assertion.1]  line 218  TypeError: unsupported operand type(s) for +

** 1 of 12 properties failed, 6 passed, 5 not checked

VERIFICATION FAILED
"""

# sv-benchmarks' quixbugs/pascal_1 under ESBMC 9f5278bb04, trimmed: the
# violated property is the list model's own assertion, and the program's
# uncaught IndexError fails alongside it.
PY_MODEL_INDEXERROR = """
Violated property:
  file /src/c2goto/library/python/list.c line 697 column 3 function __ESBMC_list_at
  IndexError: out-of-bounds read in list
  index < l->size


** Results:
pascal_1.py
  NOT CHECKED  [global.assertion.2]                                line   0  uncaught exception: IndexError
pascal_1.py, function pascal
  FAILED       [pascal.assertion.6]                                line  23  uncaught exception: IndexError
/src/c2goto/library/python/list.c, function __ESBMC_list_at
  FAILED       [__ESBMC_list_at.assertion.1]                       line 697  IndexError: out-of-bounds read in list

** 2 of 124 properties failed, 60 passed, 62 not checked

VERIFICATION FAILED
"""

PY_MODEL_INDEXERROR_AND_KEYERROR = PY_MODEL_INDEXERROR.replace(
    "uncaught exception: IndexError", "uncaught exception: KeyError")

# One run falsifying both members of the data-lookup family names neither.
PY_INDEX_AND_KEYERROR = """
Violated property:
  file p_lookup.py line 6 column 12 function main
  uncaught exception: IndexError

Violated property:
  file p_lookup.py line 8 column 4 function main
  uncaught exception: KeyError

** Results:
p_lookup.py, function main
  FAILED       [main.assertion.1]  line 6  uncaught exception: IndexError
  FAILED       [main.assertion.2]  line 8  uncaught exception: KeyError

** 2 of 4 properties failed, 2 not checked

VERIFICATION FAILED
"""

PY_INDEXERROR_AND_MODEL_TYPEERROR = PY_INDEXERROR.replace(
    "\n** 1 of 4 properties failed, 3 not checked",
    "  FAILED       [main.assertion.2]  line 7  TypeError: unsupported operand type(s) for +"
    "\n\n** 2 of 4 properties failed, 2 not checked")


class PythonPropertyTest(unittest.TestCase):
    """The Python track scores one exception family per property file.

    One ESBMC run checks every family at once, so the family a run falsified
    has to be read off the violated-property comment. Crediting a violation to
    the wrong family is a wrong answer, worth -16.
    """

    def verdict(self, output, prop):
        return wrapper.get_result_string(wrapper.parse_result(output, prop))

    def test_zerodivision_falsifies_arithmetic(self):
        self.assertEqual(
            self.verdict(PY_ZERODIVISION, wrapper.Property.py_arithmetic),
            "FALSE(ZeroDivisionError)")

    def test_zerodivision_says_nothing_about_data_lookup(self):
        self.assertEqual(
            self.verdict(PY_ZERODIVISION, wrapper.Property.py_datalookup), "Unknown")

    def test_zerodivision_says_nothing_about_assertion_safety(self):
        self.assertEqual(
            self.verdict(PY_ZERODIVISION, wrapper.Property.py_assertion), "Unknown")

    def test_indexerror_falsifies_data_lookup(self):
        self.assertEqual(
            self.verdict(PY_INDEXERROR, wrapper.Property.py_datalookup), "FALSE(IndexError)")

    def test_a_model_indexerror_is_named(self):
        self.assertEqual(
            self.verdict(PY_MODEL_INDEXERROR, wrapper.Property.py_datalookup), "FALSE(IndexError)")

    def test_a_model_indexerror_beside_a_keyerror_leaves_false_unnamed(self):
        self.assertEqual(
            self.verdict(PY_MODEL_INDEXERROR_AND_KEYERROR, wrapper.Property.py_datalookup), "FALSE")

    def test_two_exceptions_of_the_family_leave_false_unnamed(self):
        self.assertEqual(
            self.verdict(PY_INDEX_AND_KEYERROR, wrapper.Property.py_datalookup), "FALSE")

    def test_an_exception_outside_the_family_does_not_hide_the_name(self):
        self.assertEqual(
            self.verdict(PY_INDEXERROR_AND_MODEL_TYPEERROR, wrapper.Property.py_datalookup),
            "FALSE(IndexError)")

    def test_typeerror_falsifies_dynamic_typing(self):
        self.assertEqual(
            self.verdict(PY_TYPEERROR, wrapper.Property.py_dyntyping), "FALSE(TypeError)")

    def test_typeerror_says_nothing_about_arithmetic(self):
        self.assertEqual(
            self.verdict(PY_TYPEERROR, wrapper.Property.py_arithmetic), "Unknown")

    def test_model_typeerror_falsifies_dynamic_typing(self):
        self.assertEqual(
            self.verdict(PY_MODEL_TYPEERROR, wrapper.Property.py_dyntyping), "FALSE(TypeError)")

    def test_model_typeerror_says_nothing_about_arithmetic(self):
        self.assertEqual(
            self.verdict(PY_MODEL_TYPEERROR, wrapper.Property.py_arithmetic), "Unknown")

    def test_internal_len_failure_is_not_a_typeerror(self):
        self.assertEqual(
            self.verdict(PY_MODEL_FAILURE, wrapper.Property.py_dyntyping), "Unknown")

    def test_assert_falsifies_assertion_safety(self):
        self.assertEqual(
            self.verdict(PY_ASSERTION, wrapper.Property.py_assertion), "FALSE")

    def test_assert_says_nothing_about_arithmetic(self):
        self.assertEqual(
            self.verdict(PY_ASSERTION, wrapper.Property.py_arithmetic), "Unknown")

    def test_valueerror_falsifies_no_python_property(self):
        for prop in (wrapper.Property.py_assertion, wrapper.Property.py_arithmetic,
                     wrapper.Property.py_datalookup, wrapper.Property.py_dyntyping):
            self.assertEqual(self.verdict(PY_VALUEERROR, prop), "Unknown")

    def test_internal_model_failure_is_not_an_assertion_violation(self):
        self.assertEqual(
            self.verdict(PY_MODEL_FAILURE, wrapper.Property.py_assertion), "Unknown")

    def test_successful_python_run_is_true(self):
        self.assertEqual(
            self.verdict("** 0 of 7 properties failed, 7 passed\n"
                         "VERIFICATION SUCCESSFUL\n",
                         wrapper.Property.py_arithmetic), "TRUE")


# The --multi-property re-run of two SV-COMP 2027 Python tasks, trimmed. ESBMC
# pads a row's line number to three columns, and lists a module-level
# property under a bare path line rather than a ", function" header.
MULTI_FUNCTION_ROWS = """
Violated property:
  file ../../sv-benchmarks/python/vllm/vllm_check_stop_buggy.py line 74 column 4 function main
  assertion num_tokens < max_model_len
  num_tokens < max_model_len

Violated property:
  file ../../sv-benchmarks/python/vllm/vllm_check_stop_buggy.py line 75 column 4 function main
  assertion num_output_tokens < max_tokens
  num_output_tokens < max_tokens

** Results:
../../sv-benchmarks/python/vllm/vllm_check_stop_buggy.py
  PASSED       [global.assertion.1]                                line   0  uncaught exception
../../sv-benchmarks/python/vllm/vllm_check_stop_buggy.py, function main
  PASSED       [main.assertion.1]                                  line  58  assertion num_output_tokens >= 1
  FAILED       [main.assertion.2]                                  line  74  assertion num_tokens < max_model_len
  FAILED       [main.assertion.3]                                  line  75  assertion num_output_tokens < max_tokens
/esbmc-vfs/libc/library/string.c, function memcpy
  PASSED       [memcpy.null-pointer-dereference.1]                 line 343  dereference failure: NULL pointer on DST

** 2 of 67 properties failed, 65 passed

VERIFICATION FAILED
"""

MULTI_MODULE_ROWS = """
Violated property:
  file ../../sv-benchmarks/python/type-eval-py/returns_return_lambda_unsafe/main.py line 27 column 0
  assertion a >= 0
  a >= 0

Violated property:
  file ../../sv-benchmarks/python/type-eval-py/returns_return_lambda_unsafe/main.py line 28 column 0
  assertion a == n * n
  a == n * n

** Results:
../../sv-benchmarks/python/type-eval-py/returns_return_lambda_unsafe/main.py
  PASSED       [global.assertion.1]                                line   0  uncaught exception
  PASSED       [global.assertion.2]                                line  24  dereference failure: Program code accessed with non-zero offset
  FAILED       [global.assertion.3]                                line  27  assertion a >= 0
  FAILED       [global.assertion.4]                                line  28  assertion a == n * n
  PASSED       [global.assertion.5]                                line  30  assertion b >= 0.25
/esbmc-vfs/libc/library/string.c, function memcpy
  PASSED       [memcpy.null-pointer-dereference.1]                 line 343  dereference failure: NULL pointer on DST

** 2 of 68 properties failed, 66 passed

VERIFICATION FAILED
"""


def single_run(path, line, comment, function=None):
    """A run that stops at its first violation, shaped like ESBMC's output."""
    where = " column 4 function " + function if function else " column 0"
    header = path + (", function " + function if function else "")
    claim = (function or "global") + ".assertion.1"
    return ("\nViolated property:\n  file %s line %s%s\n  %s\n\n** Results:\n%s\n"
            "  FAILED       [%s]  line %3s  %s\n\nVERIFICATION FAILED\n"
            % (path, line, where, comment, header, claim, line, comment))


class FailedSitesTest(unittest.TestCase):
    """failed_sites reads every FAILED row of a --multi-property results table."""

    def test_padded_rows_under_a_function_header(self):
        self.assertEqual(wrapper.failed_sites(MULTI_FUNCTION_ROWS),
                         {("vllm_check_stop_buggy.py", "74"), ("vllm_check_stop_buggy.py", "75")})

    def test_padded_rows_under_a_module_header(self):
        self.assertEqual(wrapper.failed_sites(MULTI_MODULE_ROWS), {("main.py", "27"), ("main.py", "28")})

    def test_an_unpadded_three_digit_line(self):
        failed = MULTI_FUNCTION_ROWS.replace("  PASSED       [memcpy.", "  FAILED       [memcpy.")
        self.assertIn(("string.c", "343"), wrapper.failed_sites(failed))

    def test_a_model_violation_keeps_its_site_and_verdict(self):
        self.assertEqual(wrapper.violation_site(MODEL_DEREF_WITH_CALL_SITE),
                         ("string.c", "397"))
        self.assertEqual(
            wrapper.get_result_string(
                wrapper.parse_result(MODEL_DEREF_WITH_CALL_SITE, wrapper.Property.memory)),
            "FALSE_DEREF")

    def test_passed_rows_are_not_sites(self):
        sites = wrapper.failed_sites(MULTI_FUNCTION_ROWS) | wrapper.failed_sites(MULTI_MODULE_ROWS)
        for passed in ("0", "24", "30", "58", "343"):
            self.assertNotIn(passed, {line for _, line in sites})


class IntegerEncodingConfirmationTest(unittest.TestCase):
    """A Python violation stays FALSE only if a --ir re-run repeats it in place."""

    PASSED = "** 0 of 1 properties failed, 1 passed\n\nVERIFICATION SUCCESSFUL\n"
    TIMED_OUT = b"ERROR: Timed out\n"
    NO_LINE = PY_ASSERTION.replace(" line 5 column 4", "")

    def verify(self, prop, first, *reruns, benchmark="main.py", elapsed=0, plain_seconds=0):
        outputs = iter([first, *reruns])
        calls = []

        def fake_run(cmd_line, timeout=None):
            calls.append((cmd_line, timeout))
            out = next(outputs)
            return out if isinstance(out, bytes) else out.encode()

        with mock.patch.object(wrapper, "run", fake_run), \
                mock.patch.object(wrapper.time, "monotonic", side_effect=[0, elapsed, 0, plain_seconds]):
            result = wrapper.verify("kinduction", prop, 64, benchmark, "", False, None, None)
        return wrapper.get_result_string(result), calls

    def test_rerun_at_the_same_line_keeps_false(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, PY_ASSERTION)
        self.assertEqual(verdict, "FALSE")
        self.assertTrue(calls[1][0].endswith("--ir --z3 "))
        self.assertEqual(calls[1][1], wrapper.IR_RERUN_TIMEOUT)
        self.assertIsNone(calls[0][1])
        self.assertEqual(len(calls), 2)

    def test_a_first_run_leaving_the_full_budget_is_rerun(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.PASSED, elapsed=700)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(calls[1][1], wrapper.IR_RERUN_TIMEOUT)

    def test_a_first_run_past_the_threshold_is_unknown_without_a_rerun(self):
        elapsed = wrapper.TOTAL_BUDGET - wrapper.MIN_RERUN_BUDGET + 1
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.PASSED, elapsed=elapsed)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(calls), 1)

    def test_a_first_run_at_the_threshold_is_still_rerun(self):
        elapsed = wrapper.TOTAL_BUDGET - wrapper.MIN_RERUN_BUDGET
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.PASSED, elapsed=elapsed)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(calls[1][1], wrapper.MIN_RERUN_BUDGET)

    def test_rerun_that_passes_is_unknown_without_a_fallback(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.PASSED)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(calls), 2)

    OTHER_LINE = PY_ASSERTION.replace("line 5", "line 9")
    BOTH_LINES = PY_ASSERTION.replace("line 5 column 4", "line 9 column 4").replace(
        "  FAILED       [main.assertion.1]  line 5  assertion x != 3\n",
        "  FAILED       [main.assertion.1]  line 5  assertion x != 3\n"
        "  FAILED       [main.assertion.2]  line 9  assertion y != 4\n")

    def test_rerun_failing_at_another_line_is_unknown(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.OTHER_LINE, self.OTHER_LINE)
        self.assertEqual(verdict, "Unknown")
        self.assertTrue(calls[2][0].endswith("--ir --z3 --multi-property "))

    def test_a_fallback_failing_both_lines_keeps_the_first_runs_site(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.OTHER_LINE, self.BOTH_LINES,
                                     plain_seconds=10)
        self.assertEqual(verdict, "FALSE")
        self.assertTrue(calls[1][0].endswith("--ir --z3 "))
        self.assertTrue(calls[2][0].endswith("--ir --z3 --multi-property "))
        self.assertEqual(calls[2][1], wrapper.IR_RERUN_TIMEOUT - 10)

    VLLM = "../../sv-benchmarks/python/vllm/vllm_check_stop_buggy.py"
    LAMBDA = "../../sv-benchmarks/python/type-eval-py/returns_return_lambda_unsafe/main.py"

    def test_a_fallback_confirms_a_padded_function_row(self):
        first = single_run(self.VLLM, "75", "assertion num_output_tokens < max_tokens", "main")
        plain = single_run(self.VLLM, "74", "assertion num_tokens < max_model_len", "main")
        verdict, _ = self.verify(wrapper.Property.py_assertion, first, plain, MULTI_FUNCTION_ROWS)
        self.assertEqual(verdict, "FALSE")

    def test_a_fallback_confirms_a_padded_module_row(self):
        first = single_run(self.LAMBDA, "28", "assertion a == n * n")
        plain = single_run(self.LAMBDA, "27", "assertion a >= 0")
        verdict, _ = self.verify(wrapper.Property.py_assertion, first, plain, MULTI_MODULE_ROWS)
        self.assertEqual(verdict, "FALSE")

    def test_a_fallback_without_the_first_runs_site_failed_is_unknown(self):
        first = single_run(self.VLLM, "58", "assertion num_output_tokens >= 1", "main")
        plain = single_run(self.VLLM, "74", "assertion num_tokens < max_model_len", "main")
        verdict, _ = self.verify(wrapper.Property.py_assertion, first, plain, MULTI_FUNCTION_ROWS)
        self.assertEqual(verdict, "Unknown")

    def test_no_budget_left_for_the_fallback_is_unknown(self):
        plain_seconds = wrapper.IR_RERUN_TIMEOUT - wrapper.MIN_RERUN_BUDGET + 1
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.OTHER_LINE, self.BOTH_LINES,
                                     plain_seconds=plain_seconds)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(calls), 2)

    def test_a_fallback_at_the_threshold_is_still_made(self):
        plain_seconds = wrapper.IR_RERUN_TIMEOUT - wrapper.MIN_RERUN_BUDGET
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.OTHER_LINE, self.BOTH_LINES,
                                     plain_seconds=plain_seconds)
        self.assertEqual(verdict, "FALSE")
        self.assertEqual(calls[2][1], wrapper.MIN_RERUN_BUDGET)

    def test_rerun_timeout_is_unknown(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, self.TIMED_OUT,
                                     plain_seconds=wrapper.IR_RERUN_TIMEOUT)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(calls), 2)

    def test_rerun_failing_another_property_is_unknown(self):
        same_site_valueerror = PY_VALUEERROR.replace("p_raise_value.py", "p_assert2.py").replace("line 6 column 8", "line 5 column 4")
        verdict, _ = self.verify(wrapper.Property.py_assertion, PY_ASSERTION, same_site_valueerror, same_site_valueerror)
        self.assertEqual(verdict, "Unknown")

    def test_no_line_on_either_side_matches_on_the_file(self):
        verdict, _ = self.verify(wrapper.Property.py_assertion, self.NO_LINE, self.NO_LINE)
        self.assertEqual(verdict, "FALSE")

    def test_a_line_on_one_side_only_is_unknown(self):
        verdict, _ = self.verify(wrapper.Property.py_assertion, self.NO_LINE, PY_ASSERTION, PY_ASSERTION)
        self.assertEqual(verdict, "Unknown")

    def test_a_violation_without_a_site_is_unknown(self):
        table_only = PY_ASSERTION.split("** Results:")[1]
        table_only = "** Results:" + table_only
        verdict, _ = self.verify(wrapper.Property.py_assertion, table_only, table_only)
        self.assertEqual(verdict, "Unknown")

    def test_a_true_python_verdict_is_not_rerun(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, self.PASSED, PY_ASSERTION)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 1)

    def test_a_c_violation_is_never_rerun(self):
        with tempfile.NamedTemporaryFile("w", suffix=".c") as c_file:
            verdict, calls = self.verify(wrapper.Property.reach, "", REACH_WITH_UNCHECKED_UNWINDING, self.PASSED, benchmark=c_file.name)
        self.assertEqual(verdict, "FALSE_REACH")
        self.assertIn("--static-reachability-check", calls[0][0])
        self.assertEqual(len(calls), 2)


def write_task(directory, source, files=None):
    """Write main.py, and any other files, into a task directory."""
    for name, text in {"main.py": source, **(files or {})}.items():
        with open(os.path.join(directory, name), "w", encoding="utf-8") as f:
            f.write(text)


class FakeEsbmc:
    """Stands in for wrapper.run(): answers the first run, the values run and
    the --ir re-run, and records each command line and its timeout."""

    def __init__(self, first, ir, witness, values_run):
        self.first, self.ir, self.witness, self.values_run = first, ir, witness, values_run
        self.calls = []
        self.timeouts = []

    def __call__(self, cmd_line, timeout=None):
        self.calls.append(cmd_line)
        self.timeouts.append(timeout)
        words = shlex.split(cmd_line)
        if "--pytest-output-dir" not in words:
            return (self.ir if "--ir" in cmd_line else self.first).encode()
        if self.witness is not None:
            values_dir = words[words.index("--pytest-output-dir") + 1]
            with open(os.path.join(values_dir, "test_main.py"), "w", encoding="utf-8") as f:
                f.write(self.witness)
        return (self.values_run or self.first).encode()


class CPythonReplayTest(unittest.TestCase):
    """A FALSE stays FALSE when CPython, fed the counterexample's values, ends
    with the property's exception; anything else leaves it to the --ir re-run."""

    PASSED = IntegerEncodingConfirmationTest.PASSED
    HEADER = "import _sv_verifier\n"

    def verify(self, prop, first, source, witness, **options):
        """Run verify() on a task whose first ESBMC run says FALSE with `witness`
        as its recorded values; returns the verdict and the ESBMC command lines.
        Options: ir, files, verifier, values_run, verifier_above (the task sits
        in python/<project>/ under a python/_sv_verifier.py, as in sv-benchmarks)."""
        esbmc = FakeEsbmc(first, self.PASSED if options.get("ir") is None else options["ir"],
                          witness, options.get("values_run"))
        with tempfile.TemporaryDirectory() as root:
            task = root
            if options.get("verifier_above"):
                task = os.path.join(root, "python", "project")
                os.makedirs(task)
                write_task(os.path.join(root, "python"), "", {"_sv_verifier.py": options["verifier_above"]})
            write_task(task, source, options.get("files"))
            with mock.patch.object(wrapper, "run", esbmc), \
                    mock.patch.object(wrapper, "REPLAY_VERIFIER", options.get("verifier") or wrapper.REPLAY_VERIFIER):
                result = wrapper.verify("kinduction", prop, 64, os.path.join(task, "main.py"),
                                        "", False, None, None)
        return wrapper.get_result_string(result), esbmc.calls

    def ir_calls(self, calls):
        return [c for c in calls if c.endswith("--ir --z3 ")]

    def test_a_replay_ending_in_the_family_confirms_without_the_ir_rerun(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "xs = _sv_verifier.nondet_list(_sv_verifier.nondet_int)\nxs[3]\n",
            "witness = [\n    {'list0': [1]},\n]\n")
        self.assertEqual(verdict, "FALSE(IndexError)")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.ir_calls(calls)), 0)

    def test_a_replay_ending_normally_falls_back_to_the_ir_rerun(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "xs = _sv_verifier.nondet_list(_sv_verifier.nondet_int)\nxs[0]\n",
            "witness = [\n    {'list0': [1]},\n]\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_fallback_that_confirms_keeps_false(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "xs = _sv_verifier.nondet_list(_sv_verifier.nondet_int)\nxs[0]\n",
            "witness = [\n    {'list0': [1]},\n]\n", ir=PY_INDEXERROR)
        self.assertEqual(verdict, "FALSE(IndexError)")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_an_exception_of_another_family_does_not_confirm(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "x = _sv_verifier.nondet_int()\n1 + 'a'\n",
            "witness = [\n    {'arg0': 1},\n]\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_the_same_replay_confirms_only_its_own_property(self):
        source = self.HEADER + "x = _sv_verifier.nondet_int()\n[][x]\n"
        witness = "witness = [\n    {'arg0': 1},\n]\n"
        verdict, calls = self.verify(wrapper.Property.py_arithmetic, PY_ZERODIVISION, source, witness)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_an_overflow_error_from_a_size_limit_does_not_confirm(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "n = _sv_verifier.nondet_int()\n[0] * n\n",
            "witness = [\n    {'arg0': 9223372036854775807},\n]\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_witness_with_too_few_values_is_inconclusive_even_if_caught(self):
        source = self.HEADER + (
            "try:\n    a = _sv_verifier.nondet_int()\n    b = _sv_verifier.nondet_int()\n"
            "except BaseException:\n    pass\n[][0]\n")
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR, source, "witness = [\n    {'arg0': 1},\n]\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_missing_bool_is_completed_from_a_bit_string(self):
        source = self.HEADER + (
            "s = _sv_verifier.nondet_str()\nif _sv_verifier.nondet_bool():\n    d = {}\n    d[s]\n")
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR, source, "witness = [\n    {'arg0': 'k'},\n]\n")
        self.assertEqual(verdict, "FALSE(IndexError)")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.ir_calls(calls)), 0)

    def test_a_constant_bool_tail_covers_a_loop_asking_for_a_bool_each_pass(self):
        source = self.HEADER + (
            "n = 0\nwhile _sv_verifier.nondet_bool():\n    n += 1\n    if n > 5:\n        [][0]\n")
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR, source, "witness = [\n    {},\n]\n")
        self.assertEqual(verdict, "FALSE(IndexError)")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.ir_calls(calls)), 0)

    def test_a_scalar_is_taken_by_type_when_the_witness_order_differs(self):
        source = self.HEADER + (
            "x = _sv_verifier.nondet_int()\nf = _sv_verifier.nondet_float()\n1 / (x - 7)\n")
        verdict, calls = self.verify(
            wrapper.Property.py_arithmetic, PY_ZERODIVISION, source,
            "witness = [\n    {'arg0': 1.5, 'arg1': 7},\n]\n")
        self.assertEqual(verdict, "FALSE(ZeroDivisionError)")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.ir_calls(calls)), 0)

    def test_a_missing_witness_is_an_empty_one(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None)
        self.assertEqual(verdict, "FALSE(IndexError)")
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.ir_calls(calls)), 0)

    def test_a_program_that_asks_for_a_value_of_an_empty_witness_is_inconclusive(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "x = _sv_verifier.nondet_int()\n[][0]\n", None)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_non_printable_string_is_inconclusive(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "s = _sv_verifier.nondet_str()\n[][0]\n",
            "witness = [\n    {'arg0': '\\x01'},\n]\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_float_outside_its_range_is_inconclusive(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "f = _sv_verifier.nondet_float_range(0.0, 1.0)\n[][0]\n",
            "witness = [\n    {'arg0': 5.0},\n]\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_task_with_its_own_verifier_module_is_not_replayed(self):
        with mock.patch.object(wrapper, "replay_once", side_effect=AssertionError("replayed")):
            verdict, calls = self.verify(
                wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None,
                files={"_sv_verifier.py": "def nondet_int():\n    return 0\n"})
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_verifier_module_above_the_task_does_not_stop_the_replay(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            self.HEADER + "xs = _sv_verifier.nondet_list(_sv_verifier.nondet_int)\nxs[3]\n",
            "witness = [\n    {'list0': [1]},\n]\n",
            verifier_above="def nondet_int():\n    return 0\n")
        self.assertEqual(verdict, "FALSE(IndexError)")
        self.assertEqual(len(self.ir_calls(calls)), 0)

    def test_a_replay_that_does_not_end_falls_back_within_its_budget(self):
        started = time.monotonic()
        with mock.patch.object(wrapper, "REPLAY_BUDGET", 3):
            verdict, calls = self.verify(
                wrapper.Property.py_datalookup, PY_INDEXERROR, "while True:\n    pass\n", None)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)
        self.assertLess(time.monotonic() - started, 15)

    @unittest.skipUnless(hasattr(__builtins__ if isinstance(__builtins__, dict) is False else None, "ExceptionGroup")
                         or "ExceptionGroup" in dir(__import__("builtins")), "needs Python 3.11")
    def test_an_exception_group_is_not_read_as_its_members(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR,
            "class G(ExceptionGroup, IndexError):\n    pass\n\n\nraise G('g', [IndexError('x')])\n", None)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_missing_python_falls_back(self):
        with mock.patch.object(wrapper.sys, "executable", "/nonexistent/python3"):
            verdict, calls = self.verify(wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_no_budget_left_skips_the_replay(self):
        with mock.patch.object(wrapper, "replay_once", side_effect=AssertionError("replayed")), \
                mock.patch.object(wrapper, "TOTAL_BUDGET", 0):
            verdict, calls = self.verify(wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 0)

    # A proof under 64-bit ints is re-checked with --ir (#11078).
    WIDE = HEADER + "x = _sv_verifier.nondet_int()\nassert x <= 9223372036854775807\n"

    def test_a_proof_that_a_replayed_ir_violation_refutes_is_false(self):
        verdict, calls = self.verify(
            wrapper.Property.py_assertion, self.PASSED, self.WIDE,
            "witness = [\n    {'arg0': 9223372036854775808},\n]\n",
            ir=PY_ASSERTION, values_run=PY_ASSERTION)
        self.assertEqual(verdict, "FALSE")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def test_a_proof_stays_true_when_the_replay_does_not_fail(self):
        verdict, _ = self.verify(
            wrapper.Property.py_assertion, self.PASSED, self.WIDE,
            "witness = [\n    {'arg0': 0},\n]\n", ir=PY_ASSERTION, values_run=PY_ASSERTION)
        self.assertEqual(verdict, "TRUE")

    def test_a_proof_the_ir_rerun_also_proves_stays_true(self):
        verdict, calls = self.verify(wrapper.Property.py_assertion, self.PASSED, self.WIDE, None)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 2)

    def test_the_wrapper_is_one_file_holding_the_replay_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            written = wrapper.write_replay_files(os.path.join(directory, "replay"))
            self.assertEqual(sorted(os.listdir(written)), ["_sv_verifier.py", "launch.py"])
            for name in os.listdir(written):
                with open(os.path.join(written, name), encoding="utf-8") as f:
                    compile(f.read(), name, "exec")

    def test_the_first_run_never_carries_the_pytest_flags(self):
        _, calls = self.verify(wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None)
        self.assertEqual(sum(1 for c in calls if "--pytest" not in c and "--ir" not in c), 1)
        self.assertNotIn("--pytest", calls[0])

    def test_a_values_run_that_does_not_find_the_violation_falls_back_to_ir(self):
        verdict, calls = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None, values_run=self.PASSED)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(self.ir_calls(calls)), 1)

    def verify_after(self, first, elapsed, source="[][0]\n"):
        """verify_python() on a first run that ended `elapsed` seconds in."""
        esbmc = FakeEsbmc(first, self.PASSED, None, None)
        with tempfile.TemporaryDirectory() as task, mock.patch.object(wrapper, "run", esbmc):
            write_task(task, source)
            wrapper.verify_python(wrapper.esbmc_path + wrapper.python_search_flags("kinduction"),
                                  wrapper.Property.py_datalookup, os.path.join(task, "main.py"),
                                  time.monotonic() - elapsed, wrapper.python_search_flags("kinduction"))
        return esbmc

    def test_a_values_run_is_skipped_when_it_would_leave_no_budget_for_the_replay(self):
        esbmc = self.verify_after(PY_INDEXERROR, wrapper.TOTAL_BUDGET - wrapper.REPLAY_BUDGET - 1)
        self.assertEqual(len(esbmc.calls), 1)

    def test_a_late_violation_gives_the_values_run_what_the_replay_leaves(self):
        esbmc = self.verify_after(PY_INDEXERROR, 400)
        self.assertIn("--pytest", esbmc.calls[1])
        self.assertAlmostEqual(esbmc.timeouts[1], wrapper.TOTAL_BUDGET - 400 - wrapper.REPLAY_BUDGET, delta=1)

    def test_an_early_violation_caps_the_values_run_near_the_first_runs_time(self):
        esbmc = self.verify_after(PY_INDEXERROR, 100)
        self.assertAlmostEqual(esbmc.timeouts[1], 1.5 * 100 + 10, delta=1)

    def test_a_quick_violation_still_gives_the_values_run_its_floor(self):
        esbmc = self.verify_after(PY_INDEXERROR, 7)
        self.assertAlmostEqual(esbmc.timeouts[1], wrapper.VALUES_MIN_BUDGET, delta=1)

    def test_a_values_run_near_the_limit_stays_within_what_the_replay_leaves(self):
        esbmc = self.verify_after(PY_INDEXERROR, wrapper.TOTAL_BUDGET - wrapper.REPLAY_BUDGET - 30)
        self.assertAlmostEqual(esbmc.timeouts[1], 30, delta=1)

    def test_a_confirmation_checks_only_the_violations_bound(self):
        esbmc = self.verify_after(PY_INDEXERROR + "\nBug found (k = 53)\n", 10, "pass\n")
        self.assertIn("--k-induction", esbmc.calls[0])
        for confirmation in esbmc.calls[1:]:
            self.assertIn("--unwind 53 --no-unwinding-assertions ", confirmation)
            self.assertNotIn("--k-induction", confirmation)
            self.assertNotIn("--unlimited-k-steps", confirmation)
        self.assertTrue(any("--pytest" in c for c in esbmc.calls[1:]))
        self.assertTrue(any("--ir" in c for c in esbmc.calls[1:]))

    def test_a_bound_printed_by_the_program_is_not_read(self):
        printed = "[Counterexample]\nBug found (k = 9)\n" + PY_INDEXERROR
        esbmc = self.verify_after(printed, 10)
        self.assertIn("--k-induction", esbmc.calls[1])
        self.assertNotIn("--unwind", esbmc.calls[1])

    def test_control_without_a_bound_the_confirmation_searches_again(self):
        esbmc = self.verify_after(PY_INDEXERROR, 10, "pass\n")
        self.assertEqual(len(esbmc.calls), 3)
        for confirmation in esbmc.calls[1:]:
            self.assertIn("--k-induction", confirmation)
            self.assertNotIn("--unwind", confirmation)

    def test_only_python_runs_ask_for_the_values(self):
        _, calls = self.verify(wrapper.Property.py_datalookup, PY_INDEXERROR, "[][0]\n", None)
        self.assertNotIn("--pytest", calls[0])
        self.assertIn("--generate-pytest-testcase --pytest-values-only --pytest-output-dir", calls[1])
        self.assertNotIn("--pytest", "".join(self.ir_calls(calls)))
        with tempfile.NamedTemporaryFile("w", suffix=".c") as c_file, \
                mock.patch.object(wrapper, "confirmed_by_replay", side_effect=AssertionError("replayed")):
            esbmc = FakeEsbmc(REACH_WITH_UNCHECKED_UNWINDING, self.PASSED, None, None)
            with mock.patch.object(wrapper, "run", esbmc):
                result = wrapper.verify("kinduction", wrapper.Property.reach, 64, c_file.name,
                                        "", False, None, None)
        self.assertEqual(wrapper.get_result_string(result), "FALSE_REACH")
        self.assertNotIn("--pytest", esbmc.calls[0])

    def test_a_witness_validation_run_does_not_replay(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py") as py_file, \
                mock.patch.object(wrapper, "confirmed_by_replay", side_effect=AssertionError("replayed")):
            esbmc = FakeEsbmc(PY_INDEXERROR, self.PASSED, None, None)
            with mock.patch.object(wrapper, "run", esbmc):
                wrapper.verify("incr", wrapper.Property.py_datalookup, 64, py_file.name, "",
                               False, "w.yml", "violation")
        self.assertNotIn("--pytest", esbmc.calls[0])

    # Negative controls: a stand-in that ignores the witness, or a replay judged
    # under another property, must not confirm what the tests above confirm.
    def mutated_stand_in(self, old, new):
        self.assertIn(old, wrapper.REPLAY_VERIFIER)
        return wrapper.REPLAY_VERIFIER.replace(old, new, 1)

    def test_control_a_stand_in_returning_zero_does_not_confirm_the_scalar_case(self):
        stand_in = self.mutated_stand_in(
            "    return _pop_typed(lambda v: type(v) is int)", "    return 0")
        source = self.HEADER + "x = _sv_verifier.nondet_int()\nf = _sv_verifier.nondet_float()\n1 / (x - 7)\n"
        verdict, _ = self.verify(
            wrapper.Property.py_arithmetic, PY_ZERODIVISION, source,
            "witness = [\n    {'arg0': 1.5, 'arg1': 7},\n]\n", verifier=stand_in)
        self.assertEqual(verdict, "Unknown")

    def test_control_a_stand_in_without_the_bool_search_does_not_confirm_the_bool_case(self):
        stand_in = self.mutated_stand_in(
            "    if not _bits:\n        if _fill:", "    if not _bits:\n        if False:")
        source = self.HEADER + (
            "n = 0\nwhile _sv_verifier.nondet_bool():\n    n += 1\n    if n > 5:\n        [][0]\n")
        verdict, _ = self.verify(
            wrapper.Property.py_datalookup, PY_INDEXERROR, source, "witness = [\n    {},\n]\n",
            verifier=stand_in)
        self.assertEqual(verdict, "Unknown")


class PythonCommandLineTest(unittest.TestCase):
    """Each run reports only its property's exception family."""

    def command(self, prop):
        return wrapper.get_command_line("kinduction", prop, None, "main.py", "", False)

    def test_each_property_checks_its_own_family(self):
        cases = (
            (wrapper.Property.py_assertion, "AssertionError"),
            (wrapper.Property.py_arithmetic, "ZeroDivisionError,FloatingPointError"),
            (wrapper.Property.py_datalookup, "KeyError,IndexError"),
            (wrapper.Property.py_dyntyping, "TypeError,AttributeError"),
        )
        for prop, family in cases:
            self.assertIn("--python-check-exceptions " + family + " ", self.command(prop))


class PythonPropertyFileTest(unittest.TestCase):
    """python/properties/*.prp in sv-benchmarks, verbatim."""

    def test_each_property_file_is_recognised(self):
        cases = (
            ("CHECK( init(main()), ! uncaught(AssertionError))\n",
             wrapper.Property.py_assertion),
            ("CHECK( init(main()), ! uncaught(ZeroDivisionError))\n"
             "CHECK( init(main()), ! uncaught(FloatingPointError))\n",
             wrapper.Property.py_arithmetic),
            ("CHECK( init(main()), ! uncaught(KeyError))\n"
             "CHECK( init(main()), ! uncaught(IndexError))\n",
             wrapper.Property.py_datalookup),
            ("CHECK( init(main()), ! uncaught(TypeError))\n"
             "CHECK( init(main()), ! uncaught(AttributeError))\n",
             wrapper.Property.py_dyntyping),
        )
        for content, expected in cases:
            self.assertEqual(wrapper.python_property(content), expected)

    def test_a_c_property_file_is_not_a_python_property(self):
        self.assertIsNone(
            wrapper.python_property("CHECK( init(main()), LTL(G ! overflow) )\n"))

    def test_an_unknown_exception_family_is_not_matched(self):
        self.assertIsNone(
            wrapper.python_property("CHECK( init(main()), ! uncaught(OSError))\n"))


class PythonModulePathTest(unittest.TestCase):
    """A task in python/<project>/ imports _sv_verifier from python/.

    CPython resolves an import against the script's own directory, so the task
    fails there too unless PYTHONPATH carries the parent; sv-benchmarks' own
    check-syntax.py sets it for that reason. ESBMC follows CPython, so the
    wrapper supplies the search path.
    """

    def setUp(self):
        self.saved = os.environ.get("PYTHONPATH")

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = self.saved

    def test_task_directory_and_its_parent_are_both_reachable(self):
        os.environ.pop("PYTHONPATH", None)
        wrapper.add_python_module_path("/sv-benchmarks/python/vllm/vllm_cdiv.py")
        self.assertEqual(
            os.environ["PYTHONPATH"].split(os.pathsep),
            ["/sv-benchmarks/python/vllm", "/sv-benchmarks/python"])

    def test_an_existing_pythonpath_is_kept(self):
        os.environ["PYTHONPATH"] = "/already/here"
        wrapper.add_python_module_path("/sv-benchmarks/python/vllm/vllm_cdiv.py")
        self.assertEqual(
            os.environ["PYTHONPATH"].split(os.pathsep)[-1], "/already/here")

    def test_a_task_nested_deeper_reaches_the_verifier_module(self):
        os.environ.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as root:
            python = os.path.join(root, "python")
            task = os.path.join(python, "type-eval-py", "args_assigned_call")
            os.makedirs(task)
            with open(os.path.join(python, "_sv_verifier.py"), "w", encoding="utf-8"):
                pass
            wrapper.add_python_module_path(os.path.join(task, "main.py"))
            self.assertIn(python, os.environ["PYTHONPATH"].split(os.pathsep))

    def test_a_relative_benchmark_path_is_made_absolute(self):
        os.environ.pop("PYTHONPATH", None)
        wrapper.add_python_module_path("boto3_all_not_none.py")
        for entry in os.environ["PYTHONPATH"].split(os.pathsep):
            self.assertTrue(os.path.isabs(entry), entry)


class FallThroughTest(unittest.TestCase):
    """What a violation that decides nothing for the property under check does.

    These pin behaviour the chain in parse_result had only implicitly: a
    violated property that says nothing about the property being checked falls
    through to the SUCCESSFUL test, so an output carrying both verdicts is
    read as TRUE. Characterisation tests, so a refactoring cannot move it.
    """

    def verdict(self, output, prop):
        return wrapper.get_result_string(wrapper.parse_result(output, prop))

    LEAKLESS_FAILURE = """
Violated property:
  file main.c line 7 column 3 function main
  dereference failure: invalid pointer

** Results:
main.c, function main
  FAILED       [main.deref.1]  line 7  dereference failure: invalid pointer

VERIFICATION FAILED
"""

    def test_memcleanup_without_a_leak_is_inconclusive(self):
        self.assertEqual(
            self.verdict(self.LEAKLESS_FAILURE, wrapper.Property.memcleanup),
            "Unknown")

    def test_a_run_carrying_both_verdicts_falls_through_to_true(self):
        self.assertEqual(
            self.verdict(self.LEAKLESS_FAILURE + "VERIFICATION SUCCESSFUL\n",
                         wrapper.Property.memcleanup),
            "TRUE")

    def test_reach_on_the_unreachability_intrinsic_is_inconclusive(self):
        output = """
Violated property:
  file main.c line 7 column 3 function main
  reachability: unreachable code reached

** Results:
main.c, function main
  FAILED       [main.assertion.1]  line 7  reachability: unreachable code reached

VERIFICATION FAILED
"""
        self.assertEqual(self.verdict(output, wrapper.Property.reach), "Unknown")

    def test_memory_on_a_comment_no_rule_matches_is_inconclusive(self):
        output = """
Violated property:
  file main.c line 7 column 3 function main
  unwinding assertion loop 3 is not what this tests

** Results:
main.c, function main
  FAILED       [main.assertion.1]  line 7  some comment no rule names

VERIFICATION FAILED
"""
        self.assertEqual(self.verdict(output, wrapper.Property.memory), "Unknown")


# Test-Comp. Shaped like ESBMC 8.6 output on reducercommutativity/rangesum10.i
# in Test-Comp 2027.
TESTCOMP_REACH_WITH_UNCHECKED_UNWINDING = """
Violated property:
  file rangesum10.i line 61 column 6 function main
  reach_error
  0


** Results:
rangesum10.i, function main
  NOT CHECKED  [main.assertion.1]  line 54  unwinding assertion loop 3
  FAILED       [main.assertion.2]  line 61  reach_error

** 1 of 2 properties failed, 1 not checked

VERIFICATION FAILED

Bug found (k = 11)
"""

# --quiet, which coverage mode passes, drops the counterexample and with it the
# "Violated property:" block, leaving only the table row.
TESTCOMP_QUIET_VIOLATED_UNWINDING = """
** Results:
main.c, function main
  FAILED       [main.assertion.1]  line 42  unwinding assertion loop 3

VERIFICATION FAILED
"""

TESTCOMP_SUCCESSFUL = """
** Results:
main.c, function main
  PASSED       [main.assertion.1]  line 42  unwinding assertion loop 3

VERIFICATION SUCCESSFUL
"""

COVERAGE_BRANCHES = "COVER( init(main()), FQL(COVER EDGES(@DECISIONEDGE)) )\n"
COVERAGE_CONDITIONS = "COVER( init(main()), FQL(COVER EDGES(@CONDITIONEDGE)) )\n"
COVERAGE_STATEMENTS = "COVER( init(main()), FQL(COVER EDGES(@BASICBLOCKENTRY)) )\n"
COVERAGE_ERROR_CALL = "COVER( init(main()), FQL(COVER EDGES(@CALL(reach_error))) )\n"
UNREACH_CALL = "CHECK( init(main()), LTL(G ! call(reach_error())) )\n"


class TestCompParseResultTest(unittest.TestCase):

    def verdict(self, output):
        return wrapper.get_result_string(wrapper.testcomp_parse_result(output))

    def test_unchecked_unwinding_row_does_not_mask_the_reach_violation(self):
        self.assertEqual(self.verdict(TESTCOMP_REACH_WITH_UNCHECKED_UNWINDING), "FALSE_REACH")

    def test_violated_unwinding_assertion_is_unknown(self):
        self.assertEqual(self.verdict(VIOLATED_UNWINDING), "Unknown")

    def test_quiet_violated_unwinding_assertion_is_unknown(self):
        self.assertEqual(self.verdict(TESTCOMP_QUIET_VIOLATED_UNWINDING), "Unknown")

    def test_successful_run_is_true(self):
        self.assertEqual(self.verdict(TESTCOMP_SUCCESSFUL), "TRUE")

    def test_timeout(self):
        self.assertEqual(self.verdict("ERROR: Timed out\n"), "Timed out")


def dry_run(prp_content, *options):
    # -n prints the ESBMC command and stops before running it
    with tempfile.TemporaryDirectory() as d:
        prp = os.path.join(d, "goal.prp")
        task = os.path.join(d, "task.c")
        with open(prp, "w") as f:
            f.write(prp_content)
        with open(task, "w") as f:
            f.write("int main() { return 0; }\n")
        return subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "esbmc-wrapper.py"),
             "-n", "-p", prp, "-s", "kinduction", *options, task],
            capture_output=True, text=True, check=True, cwd=d).stdout


class TestCompRunTest(unittest.TestCase):
    """benchexec's tool-info runs esbmc-wrapper.py for SV-COMP and Test-Comp alike."""

    def test_coverage_option_or_cover_property_is_testcomp(self):
        self.assertTrue(wrapper.is_testcomp_run("branch-function", UNREACH_CALL))
        for content in (COVERAGE_BRANCHES, COVERAGE_ERROR_CALL):
            self.assertTrue(wrapper.is_testcomp_run(None, content))

    def test_svcomp_properties_are_not_testcomp(self):
        self.assertFalse(wrapper.is_testcomp_run(None, UNREACH_CALL))
        self.assertFalse(wrapper.is_testcomp_run(None, "CHECK( init(main()), LTL(G valid-free) )\n"))

    def test_error_call_cuts_invalid_paths(self):
        """A test reproduces only paths that pass no invalid dereference and
        no read of an uninitialised local (#10318, #10317)."""
        for concurrency in (False, True):
            with mock.patch.object(wrapper, "check_if_benchmark_contains_pthread",
                                   return_value=concurrency):
                args = shlex.split(
                    wrapper.testcomp_command_line("kinduction", wrapper.TestGoal.error_call, 64,
                                                  "main.c", None))
            self.assertIn("--conv-assert-to-assume", args)
            self.assertIn("--uninitialised-vars-check", args)
            self.assertNotIn("--no-pointer-check", args)

    def test_goals(self):
        for content in (COVERAGE_BRANCHES, COVERAGE_CONDITIONS, COVERAGE_STATEMENTS):
            self.assertEqual(wrapper.test_goal(content), wrapper.TestGoal.coverage)
        for content in (COVERAGE_ERROR_CALL, UNREACH_CALL):
            self.assertEqual(wrapper.test_goal(content), wrapper.TestGoal.error_call)
        self.assertIsNone(wrapper.test_goal("CHECK( init(main()), LTL(F end) )\n"))

    def test_branch_coverage_command(self):
        out = dry_run(COVERAGE_BRANCHES, "-o", "branch-function")
        for flag in ("--force-malloc-success", "--floatbv", "--generate-testcase",
                     "--branch-function-coverage", "--max-inductive-step 8"):
            self.assertIn(flag, out)
        self.assertNotIn("--witness-output", out)

    def test_error_call_command(self):
        out = dry_run(COVERAGE_ERROR_CALL, "-o", "branch-function")
        for flag in ("--generate-testcase", "--enable-unreachability-intrinsic", "--error-label ERROR"):
            self.assertIn(flag, out)
        self.assertNotIn("--branch-function-coverage", out)

    def test_svcomp_command_unchanged(self):
        out = dry_run(UNREACH_CALL)
        self.assertNotIn("--generate-testcase", out)
        self.assertNotIn("--force-malloc-success", out)


class ReachValidationUnwindTest(unittest.TestCase):
    """Correctness validation unrolls loops only when the witness has no
    invariants, such as ESBMC's own; violation validation never does."""

    UNROLL = "--goto-unwind --unlimited-goto-unwind"
    ESBMC = '- entry_type: "invariant_set"\n  content:\n    []\n'
    BLOCK = ('- entry_type: "invariant_set"\n  content:\n'
             '    - invariant:\n        type: "loop_invariant"\n        value: "i <= 5"\n')
    FLOW = '[{entry_type: invariant_set, content: [{invariant: {type: loop_invariant, value: i <= 5}}]}]\n'
    JSON = '[{"entry_type": "invariant_set", "content": [{"invariant": {"type": "loop_invariant"}}]}]\n'

    def command(self, witness, mode):
        with tempfile.NamedTemporaryFile("w", suffix=".yml") as w:
            w.write(witness)
            w.flush()
            return dry_run(UNREACH_CALL, "--witness", w.name, "--validate-" + mode + "-witness")

    def test_verification_unrolls(self):
        self.assertIn(self.UNROLL, dry_run(UNREACH_CALL))

    def test_invariant_free_correctness_witness_unrolls(self):
        self.assertIn(self.UNROLL, self.command(self.ESBMC, "correctness"))

    def test_invariants_keep_loops_in_every_yaml_style(self):
        for witness in (self.BLOCK, self.FLOW, self.JSON):
            self.assertNotIn("--goto-unwind", self.command(witness, "correctness"), witness)

    def test_violation_validation_keeps_loops(self):
        self.assertNotIn("--goto-unwind", self.command(self.ESBMC, "violation"))

    def test_only_verification_abstracts_products(self):
        self.assertIn("--abstract-nonlinear-step", dry_run(UNREACH_CALL))
        self.assertNotIn("--abstract-nonlinear-step", self.command(self.ESBMC, "correctness"))


class PthreadDetectionTest(unittest.TestCase):
    """Only a call to pthread_create makes a task concurrent (#9971)."""

    def detects(self, source):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write(source)
            f.flush()
            return wrapper.check_if_benchmark_contains_pthread(f.name)

    def test_a_call_is_concurrent(self):
        self.assertTrue(self.detects(
            "extern int pthread_create (pthread_t *__restrict __newthread,\n"
            "  status = pthread_create (&t, ((void *)0), f, ((void *)0));\n"))
        self.assertTrue(self.detects("  pthread_create(&t1, 0, P0, 0);\n"))

    def test_a_declaration_alone_is_not(self):
        self.assertFalse(self.detects(
            "extern int ( __attribute__((__nonnull__(1,3))) pthread_create)"
            "(pthread_t * __restrict __newthread ,\n"))
        self.assertFalse(self.detects(
            "extern int pthread_create (pthread_t *__restrict __newthread,\n"))

    def test_a_call_in_a_comment_is_not(self):
        self.assertFalse(self.detects("// pthread_create(&t, 0, f, 0);\n"))
        self.assertFalse(self.detects("/* starts\n   pthread_create(&t, 0, f, 0); */\n"))

    def test_a_call_after_a_comment_or_literal_is_concurrent(self):
        for before in ("/* a */", 'g("/*");', 'g("\\"//");', "c = '\"';", "// don't\n"):
            self.assertTrue(self.detects(before + " pthread_create(&t, 0, f, 0); /* b */\n"),
                            before)


class ThreadedTaskCommandLineTest(unittest.TestCase):
    """ESBMC, not the wrapper, configures a program that starts a thread
    (#10189)."""

    def test_a_pthread_create_call_keeps_the_common_command_line(self):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write("int main() { pthread_create(&t, 0, f, 0); }\n")
            f.flush()
            cmd = wrapper.get_command_line(
                "kinduction", wrapper.Property.reach, 64, f.name, "", False)
        self.assertIn("--k-induction", cmd)
        self.assertIn("--interval-analysis", cmd)
        self.assertNotIn("--context-bound", cmd)


class PartialOrderCommandLineTest(unittest.TestCase):
    """--partial-order replaces the flags it rejects and keeps the rest."""

    def command(self, strat, prop):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write("int main() { pthread_create(&t, 0, f, 0); }\n")
            f.flush()
            cmd = wrapper.get_command_line(strat, prop, 32, f.name, wrapper.esbmc_dargs, False)
        return wrapper.partial_order_command_line(cmd, strat).split()

    def test_reach_runs_incremental_bmc(self):
        for strat in ("kinduction", "fixed", "falsi", "incr"):
            words = self.command(strat, wrapper.Property.reach)
            self.assertIn("--partial-order", words)
            self.assertIn("--incremental-bmc", words)
            self.assertIn("--interval-analysis", words)
            self.assertIn("--memlimit", words)
            for rejected in ("--k-induction", "--falsification", "--state-hashing"):
                self.assertNotIn(rejected, words)

    def test_datarace_keeps_the_race_check(self):
        for strat in ("kinduction", "fixed", "falsi", "incr"):
            words = self.command(strat, wrapper.Property.datarace)
            for kept in ("--partial-order", "--incremental-bmc", "--data-races-check-only",
                         "--no-assertions"):
                self.assertIn(kept, words)
            for rejected in ("--k-induction", "--falsification", "--state-hashing"):
                self.assertNotIn(rejected, words)

    def test_missing_strategy_flags_give_no_command(self):
        self.assertIsNone(
            wrapper.partial_order_command_line("./esbmc task.c --no-assertions ", "kinduction"))


class PartialOrderVerdictTest(unittest.TestCase):
    """Only a TRUE or FALSE verdict under --partial-order is kept; anything
    else goes to the default command."""

    def test_verdicts_are_kept(self):
        self.assertEqual(wrapper.conclusive_verdict("VERIFICATION SUCCESSFUL\n",
                                                       wrapper.Property.datarace),
                         wrapper.Result.success)
        race = ("Violated property:\n  file main.c line 7\n  W/W data race on x\n\n"
                "VERIFICATION FAILED\n")
        self.assertEqual(wrapper.conclusive_verdict(race, wrapper.Property.datarace),
                         wrapper.Result.fail_race)
        reach = ("Violated property:\n  file main.c line 7\n  reach_error\n\n"
                 "VERIFICATION FAILED\n")
        self.assertEqual(wrapper.conclusive_verdict(reach, wrapper.Property.reach),
                         wrapper.Result.fail_reach)

    def test_no_verdict_falls_back(self):
        for output in ("ERROR: --partial-order does not support a call to "
                       "pthread_cond_timedwait yet, at file main.c line 11\n",
                       "ERROR: Timed out\n", "ERROR: Out of memory\n",
                       "ERROR: ESBMC exited abnormally (signal 6)\n", ""):
            self.assertIsNone(wrapper.conclusive_verdict(output, wrapper.Property.reach))


class PartialOrderVerifyTest(unittest.TestCase):
    """verify() keeps the --partial-order verdict and otherwise runs the
    default command."""

    REACH = "CHECK( init(main()), LTL(G ! call(reach_error())) )\n"
    TASK = "int main() { pthread_create(&t, 0, f, 0); }\n"
    FAILED = "VERIFICATION FAILED\n"
    SUCCESSFUL = "VERIFICATION SUCCESSFUL\n"

    def run_wrapper(self, po_output, default_output, po_delay=0, extra_args=()):
        """Run the wrapper on a stand-in esbmc that
        answers a --partial-order run with po_output, or sleeps po_delay
        seconds without answering, and any other with default_output."""
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("po.out", po_output), ("default.out", default_output),
                               ("task.prp", self.REACH), ("task.c", self.TASK)):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            esbmc = os.path.join(d, "esbmc")
            with open(esbmc, "w", encoding="utf-8") as f:
                po_answer = f"exec sleep {po_delay}" if po_delay else "cat po.out"
                f.write('#!/bin/sh\necho "$@" >> calls.log\n'
                        f'case "$*" in *--partial-order*) {po_answer} ;;'
                        ' *) cat default.out ;; esac\n')
            os.chmod(esbmc, 0o755)
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esbmc-wrapper.py")
            out = subprocess.run(
                [sys.executable, script, "-p", "task.prp", "-s", "kinduction", *extra_args,
                 "task.c"],
                capture_output=True, text=True, check=True, cwd=d).stdout
            with open(os.path.join(d, "calls.log"), encoding="utf-8") as f:
                calls = f.read().splitlines()
        return out.splitlines()[-1], calls

    def test_a_partial_order_verdict_is_kept(self):
        for po_output, expected in ((self.FAILED, "FALSE_REACH"), (self.SUCCESSFUL, "TRUE")):
            verdict, calls = self.run_wrapper(po_output, self.SUCCESSFUL)
            self.assertEqual(verdict, expected)
            self.assertEqual(len(calls), 1)
            self.assertIn("--partial-order", calls[0])

    def test_no_partial_order_runs_only_the_default_command(self):
        verdict, calls = self.run_wrapper(self.SUCCESSFUL, self.FAILED,
                                          extra_args=("--no-partial-order",))
        self.assertEqual(verdict, "FALSE_REACH")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("--partial-order", calls[0])

    def test_no_verdict_falls_back_to_the_default_command(self):
        verdict, calls = self.run_wrapper("ERROR: Timed out\n", self.FAILED)
        self.assertEqual(verdict, "FALSE_REACH")
        self.assertEqual(len(calls), 2)
        self.assertIn("--partial-order", calls[0])
        self.assertNotIn("--partial-order", calls[1])

    def test_the_attempt_takes_half_the_time_limit(self):
        started = time.monotonic()
        verdict, calls = self.run_wrapper(self.SUCCESSFUL, self.FAILED, po_delay=6,
                                          extra_args=("--time-limit", "4"))
        self.assertLess(time.monotonic() - started, 6)
        self.assertEqual(verdict, "FALSE_REACH")
        self.assertEqual(len(calls), 2)

    def test_the_default_limit_keeps_the_870_s_budget_split(self):
        self.assertEqual(wrapper.partial_order_timeout(wrapper.DEFAULT_TIME_LIMIT), 435)
        self.assertEqual(wrapper.partial_order_timeout(100), 50)


class PartialOrderScopeTest(unittest.TestCase):
    """A task --partial-order does not cover goes to the default command."""

    def test_uncovered_tasks_return_none(self):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write("int main() { pthread_create(&t, 0, f, 0); }\n")
            f.flush()
            threaded = f.name
            self.assertIsNone(wrapper.verify_partial_order(True, "", "incr", wrapper.Property.reach,
                                                           threaded, "witness.yml", 900))
            self.assertIsNone(wrapper.verify_partial_order(True, "", "incr", wrapper.Property.memory,
                                                           threaded, None, 900))
            self.assertIsNone(wrapper.verify_partial_order(False, "", "incr", wrapper.Property.reach,
                                                           threaded, None, 900))
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write("int main() { return 0; }\n")
            f.flush()
            self.assertIsNone(wrapper.verify_partial_order(True, "", "incr", wrapper.Property.reach,
                                                           f.name, None, 900))

    def test_reach_and_datarace_run_partial_order(self):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f, \
                mock.patch.object(wrapper, "run",
                                  return_value=b"VERIFICATION SUCCESSFUL\n") as esbmc:
            f.write("int main() { pthread_create(&t, 0, f, 0); }\n")
            f.flush()
            self.assertIsNone(wrapper.verify_partial_order(True, "./esbmc --incremental-bmc ",
                                                           "incr", wrapper.Property.overflow,
                                                           f.name, None, 900))
            esbmc.assert_not_called()
            for prop in (wrapper.Property.reach, wrapper.Property.datarace):
                self.assertEqual(wrapper.verify_partial_order(True, "./esbmc --incremental-bmc ",
                                                              "incr", prop, f.name, None, 900),
                                 wrapper.Result.success)
            self.assertEqual(esbmc.call_count, 2)


class PointerArithCheckTest(unittest.TestCase):
    """Forming an out-of-range &a[i] dereferences nothing, so memsafety runs
    without the claim that reports it (#10787)."""

    def command(self, prop):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write("int main() { return 0; }\n")
            f.flush()
            return wrapper.get_command_line("kinduction", prop, 64, f.name, "", False)

    def test_memsafety_disables_it(self):
        self.assertIn("--no-pointer-arith-check", self.command(wrapper.Property.memory))

    def test_memsafety_keeps_bounds_checks(self):
        self.assertNotIn("--no-bounds-check", self.command(wrapper.Property.memory))


class ExitMemoryLeakTest(unittest.TestCase):
    """valid-memcleanup wants all memory freed at exit() too; valid-memtrack
    does not (#13306)."""

    def command(self, prop):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write("int main() { return 0; }\n")
            f.flush()
            return wrapper.get_command_line("kinduction", prop, 64, f.name, "", False)

    def test_memcleanup_checks_at_exit(self):
        self.assertIn("--exit-memory-leak", self.command(wrapper.Property.memcleanup))

    def test_memsafety_does_not(self):
        self.assertNotIn("--exit-memory-leak", self.command(wrapper.Property.memory))


class OverflowFallbackTest(unittest.TestCase):
    """A no-overflow task runs k-induction, first with its loops and then with
    the bounded ones unrolled, and then incremental BMC."""

    OVERFLOW = """
Violated property:
  file task.c line 1 column 20 function main
  arithmetic overflow on add

VERIFICATION FAILED
"""
    SUCCESSFUL = "VERIFICATION SUCCESSFUL\n"
    UNKNOWN = "VERIFICATION UNKNOWN\n"

    def run_wrapper(self,
                    kind_output,
                    incr_output,
                    unroll_output=UNKNOWN,
                    program="int main() { return 0; }\n"):
        """Run the wrapper on a stand-in esbmc that answers by strategy."""
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("kind.out", kind_output), ("incr.out", incr_output),
                               ("unroll.out", unroll_output),
                               ("no-overflow.prp", "CHECK( init(main()), LTL(G ! overflow) )\n"),
                               ("task.c", program)):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            esbmc = os.path.join(d, "esbmc")
            with open(esbmc, "w", encoding="utf-8") as f:
                f.write('#!/bin/sh\necho "$@" >> calls.log\n'
                        'case "$*" in *--goto-unwind*) cat unroll.out ;; '
                        '*--k-induction*) cat kind.out ;; *) cat incr.out ;; esac\n')
            os.chmod(esbmc, 0o755)
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esbmc-wrapper.py")
            out = subprocess.run(
                [sys.executable, script, "-p", "no-overflow.prp", "-s", "kinduction", "task.c"],
                capture_output=True, text=True, check=True, cwd=d).stdout
            with open(os.path.join(d, "calls.log"), encoding="utf-8") as f:
                calls = f.read().splitlines()
        return out.splitlines()[-1], calls

    def test_a_proof_by_k_induction_is_kept(self):
        verdict, calls = self.run_wrapper(self.SUCCESSFUL, self.UNKNOWN)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 1)
        self.assertIn("--memlimit " + wrapper.KIND_OVERFLOW_MEMLIMIT, calls[0])
        self.assertIn(wrapper.KIND_OVERFLOW_INTERVALS, calls[0] + " ")

    def test_an_overflow_found_by_k_induction_is_kept(self):
        verdict, calls = self.run_wrapper(self.OVERFLOW, self.SUCCESSFUL)
        self.assertEqual(verdict, "FALSE_OVERFLOW")
        self.assertEqual(len(calls), 1)

    def test_a_timed_out_k_induction_falls_back_to_incremental_bmc(self):
        verdict, calls = self.run_wrapper("ERROR: Timed out\n", self.SUCCESSFUL)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 3)

    def test_an_inconclusive_k_induction_falls_back_to_incremental_bmc(self):
        verdict, calls = self.run_wrapper(self.UNKNOWN, self.OVERFLOW)
        self.assertEqual(verdict, "FALSE_OVERFLOW")
        self.assertEqual(len(calls), 3)
        self.assertIn("--incremental-bmc", calls[2])
        for flag in ("--k-induction", "--memlimit", "--interval-analysis", "--goto-unwind"):
            self.assertNotIn(flag, calls[2])

    def test_unrolling_the_bounded_loops_settles_the_task(self):
        for output, expected in ((self.SUCCESSFUL, "TRUE"), (self.OVERFLOW, "FALSE_OVERFLOW")):
            verdict, calls = self.run_wrapper(self.UNKNOWN, self.UNKNOWN, unroll_output=output)
            self.assertEqual(verdict, expected)
            self.assertEqual(calls[1:], [calls[0] + " " + wrapper.GOTO_UNWIND.strip()])

    def test_loops_are_not_unrolled_after_running_out_of_memory(self):
        verdict, calls = self.run_wrapper("ERROR: Out of memory\n",
                                          self.UNKNOWN,
                                          unroll_output=self.SUCCESSFUL)
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(calls), 2)

    def test_loops_of_a_threaded_program_are_not_unrolled(self):
        verdict, calls = self.run_wrapper(self.UNKNOWN,
                                          self.UNKNOWN,
                                          unroll_output=self.SUCCESSFUL,
                                          program="int main() { pthread_create(0, 0, f, 0); }\n")
        self.assertEqual(verdict, "Unknown")
        self.assertEqual(len(calls), 2)


class LeakFreeRoundTest(unittest.TestCase):
    """A valid-memsafety task runs without the leak check first, and only a
    violation found there is kept."""

    MEMSAFETY = ("CHECK( init(main()), LTL(G valid-free) )\n"
                 "CHECK( init(main()), LTL(G valid-deref) )\n"
                 "CHECK( init(main()), LTL(G valid-memtrack) )\n")
    REACH = "CHECK( init(main()), LTL(G ! call(reach_error())) )\n"
    VIOLATION = """
Violated property:
  file task.c line 1 column 20 function main
  dereference failure: %s

VERIFICATION FAILED
"""
    DEREF = VIOLATION % "NULL pointer"
    FREE = VIOLATION % "invalid pointer freed"
    LEAK = VIOLATION % "forgotten memory: dynamic_1_array"
    SUCCESSFUL = "VERIFICATION SUCCESSFUL\n"
    # As an ESBMC without #13363 writes them without --memory-leak-check.
    YAML = '    specification: "G ! call(reach_error())"\n'
    GRAPHML = ('<data key="specification">'
               'CHECK( init(main()), LTL(G ! call(__VERIFIER_error())) )</data>\n')

    def run_wrapper(self,
                    first,
                    second,
                    prop=MEMSAFETY,
                    extra=(),
                    per_claim="",
                    program="int main() { return 0; }\n",
                    large_step=None,
                    unrolled=""):
        """Run the wrapper on a stand-in esbmc that answers a run with the leak
        check with `second`, or with `large_step` when given and k grows by a
        factor, a per-claim one with `per_claim`, one that unrolls named loops
        with `unrolled` and any other with `first`. A per-claim run tags its
        witnesses as ESBMC does."""
        large_step = second if large_step is None else large_step
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("first.out", first), ("second.out", second), ("task.prp", prop),
                               ("task.c", program), ("yml", self.YAML), ("graphml", self.GRAPHML),
                               ("per_claim.out", per_claim), ("large_step.out", large_step),
                               ("unrolled.out", unrolled)):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            esbmc = os.path.join(d, "esbmc")
            with open(esbmc, "w", encoding="utf-8") as f:
                f.write('#!/bin/sh\necho "$@" >> calls.log\n'
                        f'case "$*" in *"{wrapper.LARGE_STEP_SEARCH}"*--memory-leak-check*)'
                        ' cat large_step.out; exit ;;'
                        ' *--memory-leak-check*) cat second.out; exit ;;'
                        ' *--multi-property*) out=per_claim tag=base-k12-0- ;;'
                        ' *--unwindsetname*) out=unrolled tag= ;;'
                        ' *) out=first tag= ;; esac\n'
                        'cat $out.out\n'
                        'grep -q "VERIFICATION FAILED" $out.out || exit 0\n'
                        'for e in yml graphml; do cp $e ${tag}witness.$e; done\n')
            os.chmod(esbmc, 0o755)
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esbmc-wrapper.py")
            out = subprocess.run(
                [sys.executable, script, "-p", "task.prp", "-s", "kinduction", *extra, "task.c"],
                capture_output=True,
                text=True,
                check=True,
                cwd=d).stdout
            texts = []
            for name in ("calls.log", "witness.yml", "witness.graphml"):
                path = os.path.join(d, name)
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as f:
                        texts.append(f.read())
                else:
                    texts.append("")
        return out.splitlines()[-1], texts[0].splitlines(), texts[1] + texts[2]

    def test_a_violation_is_kept_with_its_property_in_the_witness(self):
        for first, expected in ((self.DEREF, "FALSE_DEREF"), (self.FREE, "FALSE_FREE")):
            verdict, calls, witness = self.run_wrapper(first, self.SUCCESSFUL)
            self.assertEqual(verdict, expected)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("--multi-property", calls[0])
            self.assertIn(wrapper.LEAK_FREE_SEARCH, calls[0])
            self.assertNotIn("--k-step 2 ", calls[0])
            self.assertIn("--memlimit " + wrapper.LEAK_FREE_MEMLIMIT, calls[0])
            self.assertNotIn("memory-leak-check", calls[0])
            self.assertNotIn("--no-assertions", calls[0])
            self.assertIn("--no-summarize-array-loops", calls[0])
            self.assertNotIn("call(", witness)
            self.assertEqual(witness.count("G valid-free|valid-deref|valid-memtrack"), 2)

    def test_no_answer_is_followed_by_a_per_claim_round(self):
        for first in ("ERROR: Timed out\n", "ERROR: Out of memory\n", "VERIFICATION UNKNOWN\n"):
            verdict, calls, witness = self.run_wrapper(first, self.SUCCESSFUL, per_claim=self.DEREF)
            self.assertEqual(verdict, "FALSE_DEREF")
            self.assertEqual(calls[1:], [calls[0] + " " + wrapper.PER_CLAIM_FLAGS.strip()])
            self.assertNotIn("call(", witness)
            self.assertEqual(witness.count("G valid-free|valid-deref|valid-memtrack"), 2)

    def test_the_per_claim_round_is_trusted_for_dereferences_only(self):
        failed_assert = self.VIOLATION.replace("dereference failure: %s", "assertion p")
        for per_claim in (self.FREE, failed_assert + self.DEREF, self.SUCCESSFUL):
            verdict, calls, witness = self.run_wrapper("ERROR: Timed out\n",
                                                       self.LEAK,
                                                       per_claim=per_claim)
            self.assertEqual(verdict, "FALSE_MEMTRACK")
            self.assertEqual(len(calls), 3)
            self.assertEqual(witness, "")

    def test_a_library_model_may_have_failed_before_the_dereference(self):
        table = ("** Results:\ntask.c, function main\n"
                 "  UNKNOWN      [main.free-non-zero-offset.1]  line   9  Operand of free must have"
                 " zero pointer offset\n"
                 "/esbmc-vfs/libc/library/io.c, function getdelim\n"
                 "  %s  [getdelim.x.1]  line 306  %s\n")
        free = "Operand of free must have zero pointer offset"
        for status, comment, expected in (("UNKNOWN", "dereference failure: NULL pointer",
                                           "FALSE_DEREF"), ("PASSED", free, "FALSE_DEREF"),
                                          ("UNKNOWN", free, "TRUE"), ("NOT CHECKED", free, "TRUE"),
                                          ("UNKNOWN", "the pointer must be valid", "TRUE")):
            verdict, _, witness = self.run_wrapper("ERROR: Timed out\n",
                                                   self.SUCCESSFUL,
                                                   per_claim=self.DEREF + table % (status, comment))
            self.assertEqual(verdict, expected)
            self.assertEqual(witness == "", expected == "TRUE")

    def test_a_solver_failure_before_the_dereference_is_not_trusted(self):
        verdict, _, _ = self.run_wrapper("ERROR: Timed out\n",
                                         self.SUCCESSFUL,
                                         per_claim="ERROR: SMT solver failed on 'c'\n" + self.DEREF)
        self.assertEqual(verdict, "TRUE")

    def test_a_program_with_threads_has_no_per_claim_round(self):
        verdict, calls, _ = self.run_wrapper("ERROR: Timed out\n",
                                             self.SUCCESSFUL,
                                             per_claim=self.DEREF,
                                             program="int main() { pthread_create(0, 0, f, 0); }\n")
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 2)

    def test_a_proof_is_not_kept(self):
        verdict, calls, _ = self.run_wrapper(self.SUCCESSFUL, self.LEAK)
        self.assertEqual(verdict, "FALSE_MEMTRACK")
        self.assertEqual(len(calls), 2)
        self.assertIn(wrapper.LEAK_CHECK_FLAGS, calls[1])
        self.assertNotIn(wrapper.LEAK_FREE_SEARCH, calls[1])

    def test_the_large_step_round_changes_only_the_search_and_the_memory_cap(self):
        for large_step in ("ERROR: Timed out\n", "ERROR: Out of memory\n",
                           "VERIFICATION UNKNOWN\n"):
            verdict, calls, _ = self.run_wrapper(self.SUCCESSFUL, self.LEAK, large_step=large_step)
            self.assertEqual(verdict, "FALSE_MEMTRACK")
            self.assertEqual(len(calls), 3)
            self.assertIn("--k-step 2 ", calls[2])
            self.assertNotIn("--memlimit", calls[2])
            self.assertEqual(
                calls[1], calls[2].replace("--k-step 2 ", wrapper.LARGE_STEP_SEARCH) +
                " --memlimit " + wrapper.LARGE_STEP_MEMLIMIT)

    def test_an_answer_of_the_large_step_round_is_kept(self):
        for large_step, expected in ((self.SUCCESSFUL, "TRUE"), (self.LEAK, "FALSE_MEMTRACK"),
                                     (self.DEREF, "FALSE_DEREF")):
            verdict, calls, _ = self.run_wrapper("ERROR: Out of memory\n",
                                                 "VERIFICATION UNKNOWN\n",
                                                 large_step=large_step)
            self.assertEqual(verdict, expected)
            self.assertEqual(len(calls), 3)

    def test_a_short_time_limit_shortens_the_large_step_round(self):
        for time_limit, expected in ((900, wrapper.LARGE_STEP_TIMEOUT), (40, 10)):
            with mock.patch.object(wrapper, "run", return_value=b"") as run:
                wrapper.verify_with_large_steps("esbmc ", wrapper.Property.memory, None, time_limit)
            self.assertEqual(run.call_args.args[1], expected)

    def test_a_violation_after_a_failed_assert_is_not_kept(self):
        failed_assert = self.VIOLATION.replace("dereference failure: %s", "assertion p")
        verdict, calls, witness = self.run_wrapper(failed_assert + self.DEREF, self.SUCCESSFUL)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 2)
        self.assertEqual(witness, "")

    def test_an_assert_that_quotes_a_dereference_failure_is_not_kept(self):
        quoting = self.VIOLATION.replace("dereference failure: %s",
                                         'assertion p && "dereference failure: NULL pointer"')
        verdict, calls, _ = self.run_wrapper(quoting, self.SUCCESSFUL)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 2)

    def test_no_verdict_falls_back(self):
        for first in ("ERROR: Timed out\n", "ERROR: Out of memory\n", "VERIFICATION UNKNOWN\n"):
            verdict, calls, _ = self.run_wrapper(first, self.SUCCESSFUL)
            self.assertEqual(verdict, "TRUE")
            self.assertEqual(len(calls), 3)

    def test_other_runs_skip_it(self):
        _, calls, _ = self.run_wrapper(self.SUCCESSFUL, "", prop=self.REACH)
        self.assertFalse(
            any(search in call for search in (wrapper.LEAK_FREE_SEARCH, wrapper.LARGE_STEP_SEARCH)
                for call in calls))
        _, calls, _ = self.run_wrapper("",
                                       self.DEREF,
                                       extra=("--witness", "witness.yml",
                                              "--validate-violation-witness"))
        self.assertEqual(len(calls), 1)
        self.assertIn(wrapper.LEAK_CHECK_FLAGS, calls[0])
        self.assertNotIn(wrapper.LARGE_STEP_SEARCH, calls[0])


class ShallowFalsificationTest(unittest.TestCase):
    """An unreach-call task looks for a violation at k = 1 and 2 before the main
    run, and only a violation found there is kept."""

    REACH = LeakFreeRoundTest.REACH
    YAML = LeakFreeRoundTest.YAML
    GRAPHML = LeakFreeRoundTest.GRAPHML
    SUCCESSFUL = LeakFreeRoundTest.SUCCESSFUL
    VIOLATION = LeakFreeRoundTest.VIOLATION.replace("dereference failure: %s", "error label")
    INTRINSIC = VIOLATION.replace("error label", wrapper.UNREACHABILITY_INTRINSIC)
    run_wrapper = LeakFreeRoundTest.run_wrapper

    def test_a_violation_is_kept_with_its_witness(self):
        verdict, calls, witness = self.run_wrapper("", "", self.REACH, per_claim=self.VIOLATION)
        self.assertEqual(verdict, "FALSE_REACH")
        self.assertEqual(len(calls), 2)
        self.assertIn("--static-reachability-check", calls[0])
        for flags in ("--falsification ", wrapper.SHALLOW_SEARCH, wrapper.PER_CLAIM_FLAGS,
                      "--memlimit " + wrapper.SHALLOW_MEMLIMIT):
            self.assertIn(flags, calls[1] + " ")
        for flag in ("--k-induction", "--unlimited-k-steps", "--k-step 2 "):
            self.assertNotIn(flag, calls[1])
        self.assertEqual(witness, self.YAML + self.GRAPHML)

    def test_anything_else_goes_on_to_the_main_run(self):
        for per_claim in (self.SUCCESSFUL, self.INTRINSIC, "ERROR: Timed out\n",
                          "ERROR: Out of memory\n", "VERIFICATION UNKNOWN\n"):
            for main, expected in (("", "Unknown"), (self.VIOLATION, "FALSE_REACH"),
                                   (self.SUCCESSFUL, "TRUE")):
                verdict, calls, _ = self.run_wrapper(main, "", self.REACH, per_claim=per_claim)
                self.assertEqual(verdict, expected)
                self.assertEqual(len(calls), 3)
                self.assertIn("--k-step 2 --unlimited-k-steps ", calls[2])
                self.assertIn("--k-induction ", calls[2])
                self.assertNotIn("--multi-property", calls[2])

    def test_other_runs_skip_it(self):
        threads = "int main() { pthread_create(0, 0, f, 0); }\n"
        overflow = "CHECK( init(main()), LTL(G ! overflow) )\n"
        validation = ("--witness", "yml", "--validate-correctness-witness")
        for prop, extra, program in ((self.REACH, (), threads), (overflow, (), ""),
                                     (self.REACH, validation, ""), (self.REACH, ("-s", "incr"),
                                                                    "")):
            _, calls, _ = self.run_wrapper("", "", prop, extra, program=program)
            self.assertFalse(any(wrapper.SHALLOW_SEARCH in call + " " for call in calls))
            self.assertTrue(any("--k-step 2 " in call for call in calls))

    def test_a_dry_run_prints_the_main_command(self):
        command = dry_run(self.REACH)
        self.assertIn("--k-induction ", command)
        self.assertNotIn(wrapper.SHALLOW_SEARCH, command)

    def test_a_short_time_limit_shortens_the_round(self):
        for time_limit, expected in ((900, wrapper.SHALLOW_TIMEOUT), (40, 10)):
            with mock.patch.object(wrapper, "run", return_value=b"") as run:
                wrapper.violated_at_small_bound("esbmc --k-induction ", "kinduction",
                                                wrapper.Property.reach, os.devnull, "witness", None,
                                                time_limit)
            self.assertEqual(run.call_args.args[1], expected)


class UnrolledFillsTest(unittest.TestCase):
    """An unreach-call task whose helpers fill objects with nondet values gets a
    round that unrolls those loops completely before the main run."""

    REACH = LeakFreeRoundTest.REACH
    YAML = LeakFreeRoundTest.YAML
    GRAPHML = LeakFreeRoundTest.GRAPHML
    SUCCESSFUL = LeakFreeRoundTest.SUCCESSFUL
    VIOLATION = ShallowFalsificationTest.VIOLATION
    run_wrapper = LeakFreeRoundTest.run_wrapper
    # The shapes of sv-benchmarks' intel-tdx-module/*_havoc_object.i.
    FILLS = ("void fill(unsigned char (*dest)[], int dim0) {\n"
             "    for (int i = 0; i < dim0; i++) {\n"
             "        (*dest)[i] = __VERIFIER_nondet_uchar();\n    }\n}\n"
             "void havoc(void* base, unsigned int size) {\n"
             "    for (int i = 0; i < size; i++) {\n"
             "        *((char*)base + i) = TDXFV_NONDET_uint8t();\n    }\n}\n")
    MAIN = "int main() { return 0; }\n"

    def fills(self, source):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write(source)
            f.flush()
            return wrapper.nondet_fill_functions(f.name)

    def test_a_loop_that_stores_nondet_values_is_found(self):
        self.assertEqual(self.fills(self.FILLS + self.MAIN), ["fill", "havoc"])

    def test_other_functions_are_not_found(self):
        fill = self.FILLS[:self.FILLS.index("void havoc")]
        for old, new in (("__VERIFIER_nondet_uchar()", "0"), ("i < dim0", "i < 8"), ("i < dim0",
                                                                                     "i <= dim0"),
                         ("int i = 0", "int i = 1"), ("(*dest)[i] =", "while (1) (*dest)[i] ="),
                         ("    }\n}", "    }\n    done();\n}"), ("void fill", "/* void fill"),
                         ("for (int", "if (dim0) for (int")):
            self.assertIn(old, fill)
            self.assertEqual(self.fills(fill.replace(old, new) + "/* */" + self.MAIN), [], new)

    def test_the_round_drops_the_ranges_and_unrolls_the_fills(self):
        _, calls, _ = self.run_wrapper("", "", self.REACH, program=self.FILLS + self.MAIN)
        self.assertEqual(len(calls), 4)
        self.assertNotIn("--interval-analysis", calls[2])
        self.assertEqual(
            calls[2],
            wrapper.INTERVAL_FLAG.sub("", calls[3]).replace(wrapper.strategy_flags("kinduction"),
                                                            "--incremental-bmc ") +
            " --unwindsetname fill:0:0,havoc:0:0 --memlimit " + wrapper.NONDET_FILL_MEMLIMIT)

    def test_an_answer_is_kept(self):
        for unrolled, expected in ((self.SUCCESSFUL, "TRUE"), (self.VIOLATION, "FALSE_REACH")):
            verdict, calls, _ = self.run_wrapper("",
                                                 "",
                                                 self.REACH,
                                                 program=self.FILLS + self.MAIN,
                                                 unrolled=unrolled)
            self.assertEqual(verdict, expected)
            self.assertEqual(len(calls), 3)

    def test_no_answer_goes_on_to_the_main_run(self):
        for unrolled in ("ERROR: Timed out\n", "ERROR: Out of memory\n", "VERIFICATION UNKNOWN\n"):
            verdict, calls, _ = self.run_wrapper(self.SUCCESSFUL,
                                                 "",
                                                 self.REACH,
                                                 program=self.FILLS + self.MAIN,
                                                 unrolled=unrolled)
            self.assertEqual(verdict, "TRUE")
            self.assertEqual(len(calls), 4)
            self.assertIn("--k-induction ", calls[3])

    def test_other_runs_skip_it(self):
        threads = "int main() { pthread_create(0, 0, f, 0); }\n"
        overflow = "CHECK( init(main()), LTL(G ! overflow) )\n"
        validation = ("--witness", "yml", "--validate-correctness-witness")
        for prop, extra, program in ((self.REACH, (), self.MAIN), (self.REACH, (),
                                                                   self.FILLS + threads),
                                     (overflow, (), self.FILLS), (self.REACH, validation,
                                                                  self.FILLS),
                                     (self.REACH, ("-s", "incr"), self.FILLS)):
            _, calls, _ = self.run_wrapper("", "", prop, extra, program=program)
            self.assertFalse(any("--unwindsetname" in call for call in calls))

    def test_a_short_time_limit_shortens_the_round(self):
        with tempfile.NamedTemporaryFile("w", suffix=".i") as f:
            f.write(self.FILLS)
            f.flush()
            for time_limit, expected in ((900, wrapper.NONDET_FILL_TIMEOUT), (40, 10)):
                with mock.patch.object(wrapper, "run", return_value=b"") as run:
                    wrapper.verify_with_unrolled_fills("esbmc --k-induction ", "kinduction",
                                                       wrapper.Property.reach, f.name, None,
                                                       time_limit)
                self.assertEqual(run.call_args.args[1], expected)


class StaticRaceCheckTest(unittest.TestCase):
    """A no-data-race task asks --static-race-check first; only its exact
    race-free line is a TRUE, and anything else goes on to BMC."""

    RACE_FREE = "Static race check: no data race\n"
    FAILED = """
Violated property:
  file task.c line 3 column 20 function t
  W/W data race on c:@x

VERIFICATION FAILED
"""

    DATA_RACE = "CHECK( init(main()), LTL(G ! data-race) )\n"

    def run_wrapper(self, static_output, bmc_output, prop_text=DATA_RACE):
        """Run the wrapper on a stand-in esbmc that answers the static check
        with static_output and any other run with bmc_output."""
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("static.out", static_output), ("bmc.out", bmc_output),
                               ("task.prp", prop_text), ("task.c", "int main() { return 0; }\n")):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            esbmc = os.path.join(d, "esbmc")
            with open(esbmc, "w", encoding="utf-8") as f:
                f.write('#!/bin/sh\necho "$@" >> calls.log\n'
                        'case "$*" in *--static-race-check*) cat static.out ;;'
                        ' *) cat bmc.out ;; esac\n')
            os.chmod(esbmc, 0o755)
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esbmc-wrapper.py")
            out = subprocess.run(
                [sys.executable, script, "-p", "task.prp", "-s", "kinduction", "task.c"],
                capture_output=True, text=True, check=True, cwd=d).stdout
            with open(os.path.join(d, "calls.log"), encoding="utf-8") as f:
                calls = f.read().splitlines()
        return out.strip().splitlines()[-1], calls

    def test_a_race_free_answer_is_true_without_bmc(self):
        verdict, calls = self.run_wrapper(self.RACE_FREE, self.FAILED)
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(calls, ["--sv-comp task.c --32 --static-race-check"])

    def test_an_unknown_answer_goes_on_to_bmc(self):
        verdict, calls = self.run_wrapper(
            "Static race check: unknown, possible race on c:@x at file task.c line 3\n",
            self.FAILED)
        self.assertEqual(verdict, "FALSE_DATARACE")
        self.assertEqual(len(calls), 2)
        self.assertIn("--data-races-check-only", calls[1])

    def test_the_race_free_phrase_inside_a_reason_is_not_true(self):
        verdict, _ = self.run_wrapper(
            "Static race check: unknown, possible race on c:@x at file no data race.c\n"
            "Static race check: no data race.c\n", self.FAILED)
        self.assertEqual(verdict, "FALSE_DATARACE")

    def test_a_crash_without_an_answer_goes_on_to_bmc(self):
        verdict, calls = self.run_wrapper("ESBMC caught SIGSEGV\n", "VERIFICATION SUCCESSFUL\n")
        self.assertEqual(verdict, "TRUE")
        self.assertEqual(len(calls), 2)

    def test_other_properties_do_not_run_the_check(self):
        _, calls = self.run_wrapper(self.RACE_FREE, "VERIFICATION SUCCESSFUL\n",
                                    "CHECK( init(main()), LTL(G ! call(reach_error())) )\n")
        self.assertFalse(any("--static-race-check" in call for call in calls))

    def test_witness_validation_does_not_run_the_check(self):
        successful = b"VERIFICATION SUCCESSFUL\n"
        with mock.patch.object(wrapper, "run", return_value=successful) as esbmc, \
                tempfile.NamedTemporaryFile("w", suffix=".yml") as witness:
            wrapper.verify("kinduction", wrapper.Property.datarace, 64, "task.c", "", False,
                           witness.name, "violation")
        self.assertFalse(
            any("--static-race-check" in c.args[0] for c in esbmc.call_args_list))


class StaticReachabilityCheckTest(unittest.TestCase):
    """An unreach-call task asks --static-reachability-check first; only its
    exact line is a TRUE, and anything else goes on to BMC."""

    SAFE = b"Static reachability check: no claim can fail\n"
    UNKNOWN = (b"Static reachability check: unknown, a claim that may fail is reached at file "
               b"no claim can fail line 3\n")
    BMC = b"Violated property:\n  file t.c line 1\n  reach_error\n\nVERIFICATION FAILED\n"

    def verify(self, prop, *outputs, witness=None, source=b"int main() { return 0; }\n"):
        """The verdict and the ESBMC command lines when ESBMC prints outputs
        in turn, the last one repeated."""
        with mock.patch.object(wrapper, "run") as run, \
                tempfile.NamedTemporaryFile(suffix=".c") as task:
            task.write(source)
            task.flush()
            run.side_effect = lambda *_: outputs[min(run.call_count, len(outputs)) - 1]
            result = wrapper.verify("kinduction", prop, 64, task.name, "", False, witness, "violation")
        return result, [call.args[0] for call in run.call_args_list]

    def test_a_safe_answer_is_true_without_bmc(self):
        result, calls = self.verify(wrapper.Property.reach, self.SAFE)
        self.assertEqual(result, wrapper.Result.success)
        self.assertEqual(len(calls), 1)
        self.assertIn("--witness-output witness --static-reachability-check", calls[0])
        self.assertIn("--memlimit " + wrapper.STATIC_CHECK_MEMLIMIT, calls[0])
        self.assertIn("--interval-analysis-bitwise ", calls[0])

    def test_an_unknown_answer_goes_on_to_bmc(self):
        result, calls = self.verify(wrapper.Property.reach, self.UNKNOWN, self.BMC)
        self.assertEqual(result, wrapper.Result.fail_reach)
        self.assertNotIn("--static-reachability-check", calls[1])
        self.assertNotIn("--interval-analysis-bitwise", calls[1])

    def test_a_threaded_task_does_not_run_the_check(self):
        _, calls = self.verify(wrapper.Property.reach, self.BMC,
                               source=b"int main() { pthread_create(&t, 0, f, 0); }\n")
        self.assertFalse(any("--static-reachability-check" in c for c in calls))

    def test_other_properties_do_not_run_the_check(self):
        _, calls = self.verify(wrapper.Property.overflow, b"VERIFICATION SUCCESSFUL\n")
        self.assertFalse(any("--static-reachability-check" in c for c in calls))

    def test_witness_validation_does_not_run_the_check(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yml") as witness:
            _, calls = self.verify(wrapper.Property.reach, self.BMC, witness=witness.name)
        self.assertFalse(any("--static-reachability-check" in c for c in calls))


if __name__ == "__main__":
    unittest.main()
