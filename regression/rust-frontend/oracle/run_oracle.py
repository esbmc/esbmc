#!/usr/bin/env python3
"""Check Rust fixture verdicts by running each fixture natively.

Each fixture under regression/rust-frontend whose test.desc expects
VERIFICATION SUCCESSFUL or FAILED is compiled with the pinned rustc against
esbmc.rs (this directory) instead of the frontend's runtime.

- A FAILED fixture is verified with ESBMC; the nondet values of its
  counterexample are replayed in trace order and the binary must panic at the
  line ESBMC reported, with the same message.
- A SUCCESSFUL fixture is run on every input sequence when all its nondet
  values are bool, u8 or i8. Otherwise wider values take MIN, MIN+1, -1, 0, 1,
  MAX-1 and MAX, and each integer literal of the source, negated and off by
  one (so that an `assume` on a constant is reachable), and --random seeded
  runs follow. A float takes NaN, the infinities, both zeros, the smallest
  subnormal and normal, MAX, +-0.5, +-1, and each literal of the source
  negated and with its neighbouring floats. If the 8-bit values make more than --max-runs sequences, they
  take the same boundary values as wider ones. No run may panic.
- A fixture verified with --memory-leak-check is built with LeakSanitizer:
  ESBMC's `forgotten memory` must be a leak report on the replayed inputs,
  and no run of a SUCCESSFUL one may leak. Kani has no leak check, so a
  FAILED one is not given to Kani.

With --kani, each fixture is also checked by Kani on a mechanical copy:
esbmc::any_<T>() becomes kani::any::<T>(), esbmc::assume becomes kani::assume,
and main gets #[kani::proof] (and #[kani::unwind(N)] from KANI_UNWIND) on the
line of `fn main`, so line numbers stay put. Kani must report the expected verdict, and
for FAILED the check ESBMC reported (same line and message). Kani formats what a
fixture prints only with -Zprint-formatting, which is passed then.

A FAILED fixture whose source contains `esbmc-oracle: enclosure draws` may
have extra values after its inputs in ESBMC's counterexample: the nondet
results ESBMC draws for enclosures such as `powi`, which natively the library
computes, for the bits of a NaN stored in a union, which natively the
hardware picks, and for the iteration order of a hash table, if the failure
does not depend on it.

A fixture whose source contains `esbmc-oracle: random hasher` depends on the
bucket std's randomly seeded hasher gives an entry. A FAILED one is replayed
until a run panics, at most --random times. ESBMC reports the use of the stale
pointer, and natively an assertion on that line or a later one fails instead. A
SUCCESSFUL one also gets the --random runs if its inputs are exhausted.

A run that ends with an exit status of its own (`process::exit`, an `ExitCode` or an
`Err` from `main`) has not failed. Kani reports `process::exit` as a failed check, so in
its copy the call ends the path. `process::abort` names no line, natively or to Kani.

A loop invariant is evaluated natively on entry to the loop only, and becomes
Kani's #[kani::loop_invariant(..)]. A FAILED fixture whose source contains
`esbmc-oracle: not inductive` fails because an iteration breaks the invariant,
which no native run shows: only Kani checks it.

A function contract that --enforce-contract or --replace-call-with-contract uses is
checked natively where ESBMC checks it (see contracts.py), and becomes Kani's
#[kani::requires(..)] and #[kani::ensures(..)]: `main` is the #[kani::proof_for_contract]
of each enforced function in turn, or has a #[kani::stub_verified] for each replaced
one. A source that contains `esbmc-oracle: abstracted` has a verdict that follows from a
contract and not from the body of its function, which is what a native run shows: only
Kani checks it.

Fixtures without a verdict (rejections, UNKNOWN) are skipped. Exit status 1
means some fixture disagreed with ESBMC.
"""

import argparse
import concurrent.futures
import math
import os
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from contracts import ABSTRACTED, CLAUSE, MESSAGES, Contracts

ORACLE_DIR = Path(__file__).resolve().parent
SUITE_DIR = ORACLE_DIR.parent
RUSTFLAGS = ["-Coverflow-checks=on", "-Cdebug-assertions=on", "-Cdebuginfo=line-tables-only"]
NEED = re.compile(r"^esbmc-oracle: need (\w+)$", re.M)
PANIC = re.compile(r"panicked at (?P<file>[^:\n]+):(?P<line>\d+):\d+:\n(?P<msg>.*)")
# Rust integer literals: decimal, 0x/0o/0b, `_` separators, type suffix.
LITERAL = re.compile(
    r"\b(0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+|[0-9][0-9_]*)(?:[iu](?:8|16|32|64|size))?\b")
FLOAT_LITERAL = re.compile(r"\b([0-9][0-9_]*(?:\.[0-9][0-9_]*)?(?:e[+-]?[0-9]+)?)(?:f32|f64)?\b")
# Rust char literals: one character or a `\u{...}` escape.
CHAR_LITERAL = re.compile(r"'(?:\\u\{([0-9a-fA-F_]+)\}|([^'\\]))'")
ENCLOSURE_DRAWS = "esbmc-oracle: enclosure draws"
RANDOM_HASHER = "esbmc-oracle: random hasher"
NOT_INDUCTIVE = "esbmc-oracle: not inductive"
LOOP_INVARIANT = re.compile(r"esbmc::loop_invariant\(\|\| (.*)\);$", re.M)
KANI_INVARIANT = {
    "loop invariant base case": "Check invariant before entry",
    "loop invariant inductive step": "Check invariant after step",
}
KANI_LOOPS = "#![feature(stmt_expr_attributes, proc_macro_hygiene)] "
LEAK = "LeakSanitizer: detected memory leaks"
FORGOTTEN = "dereference failure: forgotten memory"
SIGSEGV = -11
SIGABRT = -6
ABORT = "abort"
OVERFLOWED = "has overflowed its stack"
CHOOSES_STATUS = re.compile(r"\bprocess::exit\b|\bExitCode\b")
KANI_ABORT = "Function abort() was invoked"
KANI_EXIT = "fn kani_exit(_: i32) -> ! { kani::assume(false); unreachable!() } "
CLEANUP_ABORT = "panic in a destructor during cleanup"
NON_UNWINDING = "thread caused non-unwinding panic"
ECHO = re.compile(r"^esbmc-oracle: (\w+) (\S+)$", re.M)
ANY_CALL = re.compile(r"esbmc::any_(\w+)\s*\(")
INPUT = re.compile(r"<input>([^<]*)</input>")
PROPERTY = re.compile(
    r"^Violated property:\n\s+file (?P<file>\S+) line (?P<line>\d+)[^\n]*\n"
    r"\s+(?P<msg>[^\n]*)", re.M)

PRINT = re.compile(r"\b(?:e?print(?:ln)?|dbg)!")
# Enough for the formatting loops of the fixtures that print.
KANI_PRINT_UNWIND = 20
# Kani replaces `eprintln!` but not `dbg!`, whose write to stderr it does not support. Unlike
# std's, this one prints each value before it evaluates the next.
KANI_DBG = ("macro_rules! dbg { () => { eprintln!() }; "
            "($v:expr) => { match $v { v => { eprintln!(\"{:#?}\", &&v); v } } }; "
            "($($v:expr),+) => { ($(dbg!($v)),+,) }; } ")
# std's `Once` retries a weak compare-exchange, which Kani does not let fail.
ONCE = re.compile(r"\b(?:Once|OnceLock|LazyLock)\b")
KANI_ONCE_UNWIND = 3
# Loop iterations or recursion depth + 1, from each fixture's own bound.
KANI_UNWIND = {
    # core's skip search: its longest run of letters is 402, and of numeric characters 34.
    "char_case_alphabetic_fail": 403,
    "char_case_alphabetic_pass": 403,
    "char_class_const_fail": 403,
    "char_class_fn_pointer_fail": 403,
    "char_class_fn_pointer_pass": 403,
    "char_class_const_pass": 403,
    "char_is_alphabetic_fail": 403,
    "char_is_alphabetic_pass": 403,
    "char_is_alphanumeric_fail": 403,
    "char_is_alphanumeric_pass": 403,
    "char_is_numeric_fail": 35,
    "char_is_numeric_pass": 35,
    "char_is_whitespace_fail": 403,
    "char_is_whitespace_pass": 403,
    "str_class_pattern_fail": 403,
    "str_class_pattern_pass": 403,
    "str_class_split_fail": 403,
    "str_class_split_pass": 403,
    "process_exit_loop_fail": 8,
    "process_exit_loop_pass": 8,
    "arc_default_slice_pass": 2,
    "unsafe_arc_default_weak_from_raw_pass": 2,
    "box_new_fn_value_collect_fail": 4,
    "box_new_fn_value_collect_pass": 4,
    "format_debug_lazy_cell_fail": 34,
    "format_debug_lazy_cell_pass": 34,
    "format_debug_lazy_lock_fail": 34,
    "format_debug_lazy_lock_pass": 34,
    "format_debug_literal_fail": 34,
    "format_debug_literal_lines_fail": 34,
    "format_debug_literal_lines_pass": 34,
    "format_debug_literal_options_pass": 34,
    "format_debug_literal_pass": 44,
    "format_debug_once_cell_fail": 34,
    "format_debug_once_cell_pass": 34,
    "format_debug_once_lock_fail": 34,
    "format_debug_once_lock_pass": 34,
    "format_debug_ref_cell_fail": 34,
    "format_debug_ref_cell_nested_pass": 60,
    "format_debug_ref_cell_pass": 34,
    "format_debug_ref_cell_pretty_fail": 60,
    "format_debug_ref_cell_pretty_pass": 60,
    "format_debug_ref_cell_symbolic_fail": 34,
    "format_debug_ref_cell_symbolic_pass": 34,
    "io_read_to_string_fail": 4,
    "io_read_to_string_pass": 6,
    "io_read_until_fail": 6,
    "io_read_until_pass": 6,
    "io_user_reader_fail": 4,
    "io_user_reader_pass": 6,
    "io_user_writer_fail": 4,
    "io_user_writer_pass": 4,
    "io_vec_deque_pass": 4,
    "io_write_slice_pass": 5,
    "vecdeque_append_box_pass": 6,
    "vecdeque_box_grow_fail": 6,
    "vecdeque_box_grow_pass": 6,
    "vecdeque_drain_box_fail": 6,
    "vecdeque_drain_box_pass": 6,
    "vecdeque_drop_order_fail": 6,
    "vecdeque_drop_order_pass": 6,
    "vecdeque_insert_box_fail": 6,
    "vecdeque_insert_box_pass": 6,
    "vecdeque_into_iter_box_pass": 6,
    "vecdeque_leak_pass": 6,
    "vecdeque_overlap_fail": 9,
    "vecdeque_overlap_pass": 9,
    "vecdeque_padding_fail": 9,
    "vecdeque_padding_pass": 9,
    "vecdeque_rc_fail": 6,
    "vecdeque_rc_pass": 6,
    "vecdeque_rotate_box_pass": 6,
    "vecdeque_shrink_box_pass": 6,
    "vecdeque_string_fail": 6,
    "vecdeque_string_pass": 6,
    "vecdeque_tuple_fail": 6,
    "vecdeque_tuple_pass": 6,
    "vecdeque_uninit_fail": 6,
    "arc_make_mut_weak_fail": 3,
    "arc_make_mut_weak_pass": 3,
    "arc_weak_count_fail": 3,
    "arc_weak_dyn_fail": 3,
    "arc_weak_dyn_pass": 3,
    "arc_weak_fail": 3,
    "arc_weak_free_pass": 3,
    "arc_weak_get_mut_fail": 3,
    "arc_weak_get_mut_pass": 3,
    "arc_weak_macro_exchange_fail": 3,
    "arc_weak_new_cyclic_fail": 3,
    "arc_weak_new_cyclic_pass": 3,
    "arc_weak_no_std_fail": 3,
    "arc_weak_no_std_pass": 3,
    "arc_weak_parent_fail": 3,
    "arc_weak_parent_pass": 3,
    "arc_weak_pass": 3,
    "arc_weak_slice_pass": 3,
    "arc_weak_upgrade_keeps_pass": 3,
    "arc_weak_user_drop_fail": 3,
    "arc_weak_user_drop_pass": 3,
    "arc_weak_user_exchange_fail": 3,
    "arc_weak_vec_pass": 4,
    "write_copy_of_slice_pass": 5,
    "write_copy_of_slice_types_pass": 5,
    "write_copy_of_slice_vec_pass": 5,
    "write_copy_of_slice_symbolic_pass": 5,
    "write_copy_of_slice_symbolic_fail": 5,
    "write_copy_of_slice_bool_fail": 5,
    "write_copy_of_slice_partial_fail": 5,
    "write_slice_empty_pass": 5,
    "write_clone_of_slice_pass": 5,
    "write_clone_of_slice_impl_pass": 5,
    "write_clone_of_slice_impl_fail": 5,
    "write_clone_of_slice_panic_fail": 5,
    "write_clone_of_slice_len_fail": 5,
    "once_call_pass": 4,
    "lazy_lock_static_pass": 4,
    "lazy_lock_static_fail": 4,
    "lazy_lock_map_pass": 20,
    "lazy_lock_map_fail": 20,
    "once_lock_vec_loop_pass": 5,
    "once_lock_vec_loop_fail": 5,
    "lazy_lock_mutex_string_pass": 4,
    "assume_init_slice_symbolic_fail": 5,
    "assume_init_slice_symbolic_pass": 5,
    "assume_init_slice_drop_pass": 4,
    "assume_init_slice_drop_count_fail": 4,
    "hash_map_cow_key_pass": 20,
    "hash_map_cow_key_fail": 20,
    "btree_set_union_pass": 12,
    "btree_set_union_fail": 12,
    "cow_str_pass": 6,
    "cow_str_fail": 7,
    "cow_to_mut_pass": 4,
    "cow_to_mut_fail": 4,
    "cow_add_pass": 6,
    "cow_add_fail": 4,
    "cow_convert_pass": 4,
    "cow_convert_fail": 4,
    "cow_slice_pass": 8,
    "cow_format_pass": 20,
    "cow_format_fail": 20,
    "cow_leak_pass": 5,
    "cow_unsafe_pass": 5,
    "cow_dangling_fail": 4,
    "cow_print_effect_fail": 8,
    "box_error_from_cow_pass": 6,
    "box_error_from_cow_fail": 6,
    "cow_user_owned_pass": 3,
    "str_replace_pass": 8,
    "str_replace_fail": 6,
    "str_replace_branch_pass": 6,
    "str_replace_ascii_fail": 5,
    "str_replace_char_pass": 5,
    "str_replace_char_fail": 5,
    "str_replace_pattern_pass": 8,
    "str_replacen_pass": 7,
    "str_replacen_fail": 7,
    "str_repeat_pass": 12,
    "str_repeat_fail": 8,
    "slice_repeat_pass": 8,
    "slice_repeat_fail": 8,
    "slice_repeat_symbolic_pass": 12,
    "str_to_ascii_case_pass": 10,
    "str_to_ascii_case_fail": 5,
    "slice_to_ascii_case_pass": 4,
    "slice_to_ascii_case_fail": 4,
    "align_offset_loop_pass": 18,
    "align_offset_loop_fail": 18,
    "align_to_loop_pass": 34,
    "align_to_loop_fail": 34,
    "format_derived_precision_fail": 45,
    "format_derived_precision_pass": 45,
    "format_count_order_fail": 20,
    "format_count_range_fail": 20,
    "format_count_range_pass": 20,
    "format_precision_argument_fail": 20,
    "format_precision_argument_pass": 20,
    "format_user_count_fail": 20,
    "format_user_count_pass": 20,
    "format_width_argument_fail": 20,
    "format_width_argument_pass": 20,
    "format_width_choice_fail": 20,
    "format_width_choice_pass": 20,
    "string_write_count_fail": 20,
    "string_write_count_pass": 20,
    "format_precision_capacity_fail": 20,
    "format_precision_capacity_pass": 20,
    "format_precision_fail": 20,
    "format_precision_pass": 20,
    "format_precision_scalar_fail": 20,
    "format_precision_scalar_pass": 20,
    "format_precision_symbolic_fail": 20,
    "format_precision_symbolic_pass": 20,
    "format_precision_width_fail": 20,
    "format_user_precision_fail": 20,
    "format_user_precision_pass": 20,
    "print_count_fail": 20,
    "print_count_pass": 20,
    "print_count_user_fail": 20,
    "print_user_precision_fail": 20,
    "print_user_precision_pass": 20,
    "string_write_precision_fail": 20,
    "string_write_precision_pass": 20,
    "string_write_precision_symbolic_fail": 20,
    "string_write_precision_symbolic_pass": 20,
    "slice_concat_str_pass": 6,
    "slice_concat_str_fail": 5,
    "slice_concat_vec_pass": 6,
    "slice_concat_vec_fail": 5,
    "slice_concat_leak_pass": 5,
    "slice_concat_len_overflow_fail": 4,
    "slice_join_str_pass": 16,
    "slice_join_str_fail": 9,
    "slice_join_string_pass": 7,
    "slice_join_string_fail": 6,
    "slice_join_borrow_grows_fail": 5,
    "slice_join_borrow_shrinks_pass": 7,
    "slice_join_len_overflow_fail": 4,
    "slice_join_elem_pass": 12,
    "slice_join_elem_fail": 5,
    "slice_join_slice_pass": 30,
    "slice_join_slice_fail": 5,
    "slice_join_clone_pass": 5,
    "slice_join_dangling_fail": 5,
    "box_error_from_send_sync_pass": 3,
    "box_error_from_send_sync_fail": 3,
    "slice_rotate_box_fail": 4,
    "slice_rotate_box_pass": 4,
    "slice_rotate_drop_pass": 4,
    "slice_rotate_padding_pass": 9,
    "slice_rotate_range_fail": 5,
    "slice_rotate_length_pass": 5,
    "slice_rotate_length_fail": 5,
    "slice_rotate_unsafe_box_pass": 4,
    "slice_rotate_subslice_pass": 6,
    "slice_rotate_symbolic_fail": 5,
    "slice_rotate_symbolic_pass": 5,
    "slice_rotate_tuple_pass": 5,
    "slice_rotate_vec_string_pass": 4,
    "slice_sort_runs_fail": 4098,
    "slice_sort_pass": 4,
    "slice_sort_fail": 4,
    "slice_sort_unstable_pass": 4,
    "slice_sort_unstable_fail": 4,
    "slice_sort_by_key_pass": 4,
    "slice_sort_by_key_fail": 3,
    "slice_sort_by_float_pass": 3,
    "slice_sort_by_nan_fail": 3,
    "slice_sort_unstable_by_pass": 4,
    "slice_sort_unstable_by_fail": 3,
    "slice_sort_unstable_by_key_pass": 4,
    "slice_sort_unstable_by_key_fail": 3,
    "slice_sort_short_pass": 4,
    "vec_sort_by_pass": 3,
    "vec_sort_by_fail": 3,
    "vec_sort_boxes_pass": 3,
    "vec_sort_boxes_fail": 3,
    "slice_sort_long_pass": 22,
    "slice_sort_long_fail": 22,
    "slice_sort_unstable_long_pass": 22,
    "slice_sort_unstable_long_fail": 22,
    "slice_sort_merge_fail": 22,
    "slice_sort_unstable_merge_fail": 22,
    "slice_sort_total_order_fail": 22,
    "string_clone_containers_pass": 4,
    "scalar_loop_pass": 101,
    "scalar_loop_fail": 101,
    "ref_loop_kinduction_pass": 11,
    "ref_loop_kinduction_fail": 11,
    "recursion_pass": 12,
    "recursion_fail": 7,
    "recursive_tree_pass": 4,
    "recursive_tree_fail": 4,
    "generic_bound_pass": 10,
    "generic_bound_fail": 10,
    "box_recursion_pass": 5,
    "box_eq_list_pass": 4,
    "box_eq_list_fail": 4,
    "box_eq_unsized_pass": 4,
    "box_eq_unsized_fail": 4,
    "box_order_sort_pass": 4,
    "box_order_sort_fail": 3,
    "string_from_pass": 8,
    "string_from_utf16_pass": 8,
    "string_from_utf16_fail": 8,
    "string_from_utf16_lone_pass": 8,
    "string_from_utf16_lossy_pass": 8,
    "string_from_utf16_lossy_fail": 8,
    "string_from_utf16_lone_fail": 8,
    "string_from_utf16_odd_pass": 8,
    "string_from_utf16_odd_fail": 8,
    "string_from_utf16be_pass": 8,
    "string_from_utf16be_fail": 8,
    "string_from_utf16be_lone_pass": 8,
    "string_from_utf16be_lone_fail": 8,
    "string_from_utf16be_lossy_pass": 8,
    "string_from_utf16be_lossy_fail": 8,
    "string_from_utf16le_pass": 3,
    "string_from_utf16le_fail": 3,
    "str_from_utf8_pass": 12,
    "str_eq_fail": 7,
    "str_eq_symbolic_pass": 7,
    "box_dyn_pass": 4,
    "dyn_iterator_ref_pass": 5,
    "dyn_iterator_ref_fail": 5,
    "option_expect_fail": 4,
    "range_slice_pass": 5,
    "range_slice_mut_pass": 4,
    "slice_eq_tuple_pass": 3,
    "slice_eq_tuple_fail": 3,
    "slice_iter_pass": 6,
    "slice_iter_fail": 6,
    "slice_iter_empty_fail": 6,
    "slice_iter_mut_fail": 6,
    "slice_iter_rev_fail": 6,
    "slice_iter_len_fail": 6,
    "enumerate_pass": 6,
    "enumerate_fail": 6,
    "str_iter_pass": 8,
    "str_iter_fail": 8,
    "vec_unit_collect_pass": 4,
    "vec_unit_collect_fail": 4,
    "vec_drop_cond_pass": 4,
    "vec_drop_cond_fail": 4,
    "vec_drop_into_iter_pass": 4,
    "vec_drop_into_iter_fail": 4,
    "vec_into_iter_box_pass": 4,
    "vec_into_iter_zst_for_pass": 4,
    "vec_into_iter_zst_for_fail": 4,
    "vec_into_iter_zst_drop_pass": 4,
    "vec_into_iter_zst_drop_fail": 4,
    "slice_iter_unit_pass": 4,
    "slice_iter_unit_fail": 4,
    "slice_iter_zst_fn_address_pass": 4,
    "slice_iter_zst_fn_address_fail": 4,
    "slice_iter_zst_no_std_pass": 4,
    "slice_iter_zst_no_std_fail": 4,
    "slice_iter_mut_zst_pass": 4,
    "slice_iter_mut_zst_fail": 4,
    "vec_drain_unit_pass": 4,
    "vec_drain_unit_fail": 4,
    "vec_drain_zst_pass": 4,
    "vec_drain_zst_fail": 4,
    "vec_drain_zst_drop_pass": 4,
    "vec_drain_zst_drop_fail": 4,
    "vec_extend_from_within_zst_pass": 4,
    "vec_extend_from_within_zst_fail": 4,
    "vec_for_ref_pass": 4,
    "vec_for_ref_last_fail": 4,
    "vec_for_ref_wide_pass": 4,
    "vec_for_ref_wide_fail": 4,
    "vec_for_mut_pass": 4,
    "vec_for_mut_fail": 4,
    "vec_for_value_pass": 4,
    "vec_for_value_fail": 4,
    "vec_for_value_break_pass": 4,
    "vec_for_generic_pass": 4,
    "vec_for_symbolic_len_pass": 4,
    "vec_for_symbolic_len_fail": 4,
    "vecdeque_for_ref_pass": 4,
    "vecdeque_for_ref_fail": 4,
    "binary_heap_for_ref_pass": 4,
    "binary_heap_for_ref_fail": 4,
    "str_string_pattern_pass": 6,
    "str_string_pattern_fail": 6,
    "string_drain_collect_fail": 8,
    "string_drain_collect_pass": 10,
    "string_drain_drop_fail": 8,
    "string_drain_drop_pass": 8,
    "string_drain_fail": 8,
    "string_drain_forget_fail": 8,
    "string_drain_forget_pass": 8,
    "string_drain_last_pass": 8,
    "string_drain_pass": 8,
    "string_drain_push_fail": 8,
    "string_drain_push_pass": 8,
    "string_drain_size_hint_fail": 8,
    "string_drain_size_hint_pass": 8,
    "string_drain_symbolic_fail": 8,
    "string_drain_symbolic_pass": 8,
    "string_drain_utf8_fail": 8,
    "string_drain_utf8_pass": 8,
    "linked_list_pass": 5,
    "linked_list_order_fail": 4,
    "linked_list_empty_fail": 4,
    "linked_list_mut_pass": 4,
    "linked_list_alias_fail": 3,
    "linked_list_hash_pass": 10,
    "linked_list_hash_fail": 10,
    "linked_list_iter_pass": 5,
    "linked_list_iter_fail": 4,
    "linked_list_append_split_pass": 5,
    "linked_list_split_oob_fail": 3,
    "linked_list_append_fail": 4,
    "linked_list_compare_pass": 4,
    "linked_list_clone_fail": 3,
    "linked_list_collect_pass": 6,
    "linked_list_extract_if_pass": 5,
    "linked_list_extract_if_fail": 3,
    "linked_list_drop_pass": 6,
    "linked_list_drop_fail": 4,
    "linked_list_leak_pass": 5,
    "linked_list_leak_fail": 3,
    "linked_list_freed_fail": 3,
    "linked_list_elements_pass": 34,
    "linked_list_unit_pass": 5,
    "linked_list_unit_fail": 4,
    "linked_list_symbolic_pass": 6,
    "linked_list_symbolic_fail": 6,
    "tuple_clone_heap_pass": 4,
    "tuple_clone_value_pass": 4,
    "vec_macro_tuple_pass": 4,
    "vec_macro_tuple_fail": 4,
    "to_string_128_fail": 42,
    "to_string_128_pass": 42,
    "to_string_bool_fail": 7,
    "to_string_bool_pass": 7,
    "to_string_capacity_fail": 22,
    "to_string_capacity_pass": 22,
    "to_string_char_fail": 6,
    "to_string_char_pass": 6,
    "to_string_generic_fail": 8,
    "to_string_generic_pass": 8,
    "to_string_integer_fail": 8,
    "to_string_integer_pass": 8,
    "to_string_limits_fail": 22,
    "to_string_limits_pass": 22,
    "to_string_map_fail": 8,
    "to_string_map_fn_pass": 8,
    "to_string_map_pass": 8,
    "to_string_wide_fail": 8,
    "to_string_wide_pass": 8,
    "slice_sort_by_cached_key_calls_fail": 5,
    "slice_sort_by_cached_key_calls_pass": 5,
    "slice_sort_by_cached_key_fail": 5,
    "slice_sort_by_cached_key_overflow_fail": 5,
    "slice_sort_by_cached_key_padding_fail": 5,
    "slice_sort_by_cached_key_pass": 5,
    "slice_sort_by_cached_key_unit_key_pass": 5,
    "slice_sort_by_cached_key_wide_fail": 5,
    "slice_sort_by_cached_key_wide_pass": 5,
    "slice_sort_by_cached_key_zst_pass": 5,
    "vec_sort_by_cached_key_boxes_fail": 5,
    "vec_sort_by_cached_key_boxes_pass": 5,
    "vec_sort_by_cached_key_drop_fail": 5,
    "vec_sort_by_cached_key_drop_pass": 5,
    "vec_sort_by_cached_key_string_fail": 5,
    "vec_sort_by_cached_key_string_pass": 5,
}
ASSERT_CMP = re.compile(r"^assertion `left (==|!=) right` failed$")
KANI_VERDICT = re.compile(r"^VERIFICATION:- (SUCCESSFUL|FAILED)$", re.M)
KANI_FORMAT = re.compile(r'"((?:[^"\\]|\\.)*)"(?:, .*)?')
KANI_FAILED = re.compile(r'^Failed Checks: (?P<msg>.*)\n File: "[^"]*", line (?P<line>\d+)', re.M)

WIDTHS = {
    "u8": (False, 8),
    "u16": (False, 16),
    "u32": (False, 32),
    "u64": (False, 64),
    "u128": (False, 128),
    "usize": (False, 64),
    "i8": (True, 8),
    "i16": (True, 16),
    "i32": (True, 32),
    "i64": (True, 64),
    "i128": (True, 128),
    "isize": (True, 64),
}


# struct format, smallest subnormal and normal, MAX
FLOATS = {
    "f32": ("f", 2.0**-149, 2.0**-126, (2 - 2.0**-23) * 2.0**127),
    "f64": ("d", 5e-324, 2.0**-1022, sys.float_info.max),
}


def to_float(ty, text):
    """text rounded to ty, as a double."""
    value = float(text)
    try:
        return struct.unpack(FLOATS[ty][0], struct.pack(FLOATS[ty][0], value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def same_input(ty, value, expected):
    if ty not in FLOATS:
        return value == expected
    a, b = to_float(ty, value), to_float(ty, expected)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return a == b and math.copysign(1, a) == math.copysign(1, b)


def neighbours(ty, v):
    """The floats of ty just below and above the finite v."""
    fmt, subnormal = FLOATS[ty][0], FLOATS[ty][1]
    if v == 0:
        return -subnormal, subnormal
    code = {"f": "I", "d": "Q"}[fmt]
    bits = struct.unpack(code, struct.pack(fmt, v))[0]
    step = [struct.unpack(fmt, struct.pack(code, bits + d))[0] for d in (-1, 1)]
    return tuple(sorted(step))


def float_domain(ty, literals):
    _, subnormal, normal, top = FLOATS[ty]
    edges = {0.5, 1.0, subnormal, normal, top, math.inf}
    for v in literals:
        v = to_float(ty, v)
        edges |= {v, *neighbours(ty, v)}
    edges |= {-v for v in edges}
    values = [repr(v) for v in sorted(edges)] + ["0.0", "-0.0", "nan"]
    return list(dict.fromkeys(values)), False


def valid_char(v):
    """Whether v is a Unicode scalar value, the values a Rust char holds."""
    return 0 <= v <= 0x10FFFF and not 0xD800 <= v <= 0xDFFF


def char_domain(literals):
    """Scalar values at the ends of the char range, of its surrogate gap and
    of the 1-, 2- and 3-byte UTF-8 ranges, plus each literal and its
    neighbours."""
    edges = {0, 1, 0x7F, 0x80, 0x7FF, 0x800, 0xD7FF, 0xE000, 0xFFFF, 0x10000, 0x10FFFE, 0x10FFFF}
    edges |= {v + d for v in literals for d in (-1, 0, 1)}
    return [str(v) for v in sorted(edges) if valid_char(v)]


def domain(ty, literals, full8):
    """Values tried for one nondet of type ty, and whether they are all of them."""
    if ty == "bool":
        return ["0", "1"], True
    if ty in FLOATS:
        return float_domain(ty, literals[1])
    if ty == "char":
        return char_domain(literals[0]), False
    if ty not in WIDTHS:
        raise RuntimeError(f"no domain for {ty}")
    signed, bits = WIDTHS[ty]
    literals = literals[0]
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    if bits == 8 and full8:
        return [str(v) for v in range(lo, hi + 1)], True
    edges = {lo, lo + 1, -1, 0, 1, hi - 1, hi}
    edges |= {s * v + d for v in literals for s in (1, -1) for d in (-1, 0, 1)}
    return [str(v) for v in sorted(edges) if lo <= v <= hi], False


def same_property(message, esbmc_message):
    """rustc and Kani append runtime operands (`index out of bounds: the len
    is 3 but the index is 3`, `an invalid value 0x2`) to the property ESBMC names, and ESBMC prints
    each placeholder of a formatted panic as `{}`, which matches any text."""
    pattern = ".*".join(re.escape(piece) for piece in esbmc_message.split("{}"))
    return re.fullmatch(rf"{pattern}(: .*| 0x[0-9a-f]+)?", message.strip(), re.DOTALL) is not None


def same_kani_property(message, esbmc_message):
    """Kani expands assert_eq!(a, b) to assert!(a == b), so its message names
    the operands where rustc says `left == right`. For a formatted message
    Kani prints the macro's tokens (`"x = {}", x`) instead, and drops the
    `assertion ... failed: ` that assert_eq! puts before it."""
    cmp = ASSERT_CMP.match(esbmc_message)
    if cmp and re.match(rf"assertion failed: .+ {cmp[1]} .+$", message.strip()):
        return True
    tokens = KANI_FORMAT.fullmatch(message.strip())
    if tokens:
        custom = re.sub(r"^assertion `left (==|!=) right` failed: ", "", esbmc_message)
        return same_property(tokens[1], custom)
    return same_property(message, esbmc_message)


EXTERN_BLOCK = re.compile(r'extern\s+"(?:C|system)"\s*\{([^}]*)\}')
EXTERN_STATIC = re.compile(
    r"\bstatic\s+(?:mut\s+)?(\w+)\s*:\s*(bool|[iu](?:8|16|32|64|128|size)|f32|f64)\s*;")
EXTERN_FN = re.compile(
    r'(?:#\[link_name = "(\w+)"\]\s*)?\b((?:safe )?fn (\w+)(?:<\'a>)?\(([^)]*)\)'
    r'(?: -> (\w+))?);')
ZERO = {t: ("false" if t == "bool" else "0.0" if t[0] == "f" else "0")
        for t in "bool f32 f64 u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize".split()}


def any_value(t, text):
    """An expression for any value of type `t`, drawn field by field in the order
    ESBMC draws them; a struct is one that `text` defines."""
    if t in ZERO:
        return f"esbmc::any_{t}()"
    if array := re.fullmatch(r"\[(.+); (\d+)\]", t):
        return f"std::array::from_fn::<_, {array[2]}, _>(|_| {any_value(array[1], text)})"
    if cell := re.fullmatch(r"Cell<(.+)>", t):
        return f"Cell::new({any_value(cell[1], text)})"
    struct = re.search(rf"\bstruct {re.escape(t)} \{{([^}}]*)\}}", text)
    if not struct:
        raise RuntimeError(f"the oracle has no value of type {t}")
    fields = re.findall(r"(\w+): ([^,]+),", struct[1])
    return t + " { " + ", ".join(f"{f}: {any_value(u, text)}" for f, u in fields) + " }"


def parse_desc(path):
    lines = path.read_text().splitlines()
    patterns = lines[3:]
    if lines[0] != "CORE":
        raise RuntimeError(f"mode {lines[0]} is not checked")
    odd = [p for p in patterns if re.match(r"\^?VERIFICATION (SUCCESSFUL|FAILED)", p)]
    if any(p not in ("^VERIFICATION FAILED$", "^VERIFICATION SUCCESSFUL$") for p in odd):
        raise RuntimeError(f"unrecognised verdict pattern in {odd}")
    if "^VERIFICATION FAILED$" in patterns:
        verdict = "FAILED"
    elif "^VERIFICATION SUCCESSFUL$" in patterns:
        verdict = "SUCCESSFUL"
    else:
        verdict = None
    return lines[1], shlex.split(lines[2]), verdict


def run(binary, inputs, seed=None, timeout=20, backtrace="0", chooses_status=False):
    env = dict(os.environ, ESBMC_ORACLE_INPUTS=",".join(inputs), RUST_BACKTRACE=backtrace)
    env.pop("ESBMC_ORACLE_SEED", None)
    if seed is not None:
        env["ESBMC_ORACLE_SEED"] = str(seed)
    proc = subprocess.run([binary],
                          env=env,
                          capture_output=True,
                          text=True,
                          errors="replace",
                          check=False,
                          timeout=timeout)
    if "panicked at" in proc.stderr and "esbmc-oracle:" in proc.stderr.split("panicked at")[1]:
        raise RuntimeError(f"oracle harness error: {proc.stderr}")
    # A `main` that returns `Err` exits with status 1, which is no panic.
    returned_err = (proc.returncode == 1 and "panicked at" not in proc.stderr
                    and re.search(r"^Error: ", proc.stderr, re.MULTILINE))
    # Neither is a status that a program chose which can choose one.
    chosen = chooses_status and proc.returncode > 0 and not any(
        mark in proc.stderr for mark in ("panicked at", "esbmc-oracle: need ", "LeakSanitizer"))
    return 0 if returned_err or chosen else proc.returncode, proc.stderr


class Fixture:

    def __init__(self, name, args):
        self.name = name
        self.dir = SUITE_DIR / name
        self.source, self.flags, self.verdict = parse_desc(self.dir / "test.desc")
        self.invariants = "--loop-invariant-check" in self.flags
        self.leaks = "--memory-leak-check" in self.flags
        self.args = args
        text = (self.dir / self.source).read_text()
        self.not_inductive = NOT_INDUCTIVE in text
        self.abstracted = ABSTRACTED in text
        self.contracts = Contracts(text, self.flags)
        chars = {
            int(code.replace("_", ""), 16) if code else ord(c)
            for code, c in CHAR_LITERAL.findall(text)
        }
        # Python rejects the leading zeros of a decimal literal such as `04`.
        literals = [m.replace("_", "") for m in LITERAL.findall(text)]
        ints = {int(re.sub(r"^0+(?=\d)", "", m), 0) for m in literals}
        self.literals = (ints | chars,
                         {float(m.replace("_", "")) for m in FLOAT_LITERAL.findall(text)})
        self.random_hasher = RANDOM_HASHER in text
        self.chooses_status = CHOOSES_STATUS.search(text) is not None
        self.cex = None

    @staticmethod
    def extern_functions(text, kani):
        """A definition of each `extern` function, which reads what its
        reference arguments point to, assigns the next inputs to what its `&mut`
        ones do and to every `extern` `static mut`, and returns another. The
        declaration stays, so that a native call goes through the linker; Kani
        does not resolve it to a definition in the crate, so there it is replaced."""
        blocks = "".join(EXTERN_BLOCK.findall(text))
        writes = "".join(f"{n} = esbmc::any_{t}(); "
                         for n, t in dict.fromkeys(EXTERN_STATIC.findall(blocks))
                         if re.search(rf"static mut {n}\b", blocks))
        if len(re.findall(r"\bfn\s", blocks)) != len(EXTERN_FN.findall(blocks)):
            raise RuntimeError("an `extern` function has a declaration the oracle cannot define")
        defs = ""
        for link_name, declaration, name, params, result in EXTERN_FN.findall(blocks):
            params = params.replace("'a ", "")
            reads = "".join(f"std::ptr::read({n}); " for n in re.findall(r"(\w+): &", params))
            fills = "".join(f"*{n} = {any_value(t, text)}; "
                            for n, t in re.findall(r"(\w+): &mut ([^,]+)", params))
            body = f"unsafe {{ {reads}{fills}{writes}}} " if reads or writes else ""
            body += f"esbmc::any_{result}()" if result else ""
            returns = f" -> {result}" if result else ""
            # C's calling convention lets a definition ignore variadic arguments.
            params = params.removesuffix(", ...")
            if kani:
                blank = "\n" * declaration.count("\n")
                text = text.replace(f"{declaration};", blank, 1)
                text = text.replace(f'#[link_name = "{link_name}"]', "", 1)
                unsafe = "" if declaration.startswith("safe ") else "unsafe "
                defs += f'\n{unsafe}extern "C" fn {name}({params}){returns} {{ {body} }}'
            else:
                defs += (f'\n#[export_name = "{link_name or name}"] '
                         f'extern "C" fn __oracle_{name}({params}){returns} {{ {body} }}')
        return text + defs

    def source_path(self, workdir):
        """The fixture source; one declaring `extern` items is copied with a
        definition for each. A static is assigned the next input at the start of
        `main`, as ESBMC's nondet global is assigned at entry. Lines are kept."""
        text = (self.dir / self.source).read_text()
        names = list(
            dict.fromkeys(m for block in EXTERN_BLOCK.findall(text)
                          for m in EXTERN_STATIC.findall(block)))
        if self.contracts:
            text = self.contracts.native()
        elif not names and not EXTERN_FN.search("".join(EXTERN_BLOCK.findall(text))):
            return self.dir / self.source
        text = self.extern_functions(text, False)
        defs = "".join(
            f'\n#[allow(non_upper_case_globals)] #[export_name = "{n}"] '
            f"static mut __oracle_{n}: {t} = {ZERO[t]};" for n, t in names)
        sets = "".join(f"__oracle_{n} = esbmc::any_{t}(); " for n, t in names)
        count = 1
        if names:
            text, count = re.subn(r"fn main\(\) \{",
                                  "fn main() { unsafe { " + sets + "} ",
                                  text,
                                  count=1)
        if count != 1:
            raise RuntimeError("no `fn main() {` to initialise the extern statics")
        out = Path(workdir) / f"{self.name}_src" / self.source
        out.parent.mkdir(exist_ok=True)
        out.write_text(text + defs)
        return out

    def edition(self):
        """The Rust edition ESBMC compiles the fixture for."""
        if "--rust-edition" in self.flags:
            return self.flags[self.flags.index("--rust-edition") + 1]
        return "2021"

    def compile(self, workdir):
        binary = Path(workdir) / self.name
        sanitizer = ["-Zsanitizer=leak"] if self.leaks else []
        rlib = self.args.leak_rlib if self.leaks else self.args.rlib
        proc = subprocess.run([
            self.args.rustc, *RUSTFLAGS, f"--edition={self.edition()}", *sanitizer, "--extern",
            f"esbmc={rlib}", "-o",
            str(binary),
            str(self.source_path(workdir))
        ],
                              capture_output=True,
                              text=True,
                              check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"rustc failed:\n{proc.stderr}")
        return str(binary)

    def counterexample(self):
        """ESBMC's violated property and the nondet values of its trace, which
        --generate-testcase writes to testcase.xml in trace order. A source that
        draws none runs without it: it turns off the splitting of structs, and
        some loops then do not fold."""
        if self.cex is not None:
            return self.cex
        source = (self.dir / self.source).read_text()
        # An `extern` item is a draw too, which source_path() adds.
        draws = (ANY_CALL.search(source) or EXTERN_BLOCK.search(source)
                 or ENCLOSURE_DRAWS in source)
        with tempfile.TemporaryDirectory() as cwd:
            cmd = [
                self.args.esbmc,
                str(self.dir / self.source), *self.flags, *self.args.esbmc_flag,
                *(["--generate-testcase"] if draws else [])
            ]
            proc = subprocess.run(cmd,
                                  cwd=cwd,
                                  capture_output=True,
                                  text=True,
                                  check=False,
                                  timeout=self.args.esbmc_timeout)
            out = proc.stdout + proc.stderr
            if not re.search(r"^VERIFICATION FAILED$", out, re.M):
                raise RuntimeError(f"ESBMC did not report a violation:\n{out[-2000:]}")
            testcase = Path(cwd) / "testcase.xml"
            values = INPUT.findall(testcase.read_text()) if testcase.exists() else []
        if not values and ANY_CALL.search(source):
            raise RuntimeError("ESBMC wrote no test case")
        prop = PROPERTY.search(out)
        if not prop and self.leaks and FORGOTTEN in out:
            self.cex = values, None, FORGOTTEN
            return self.cex
        if not prop:
            raise RuntimeError(f"no violated property in ESBMC's output:\n{out[-2000:]}")
        self.cex = values, int(prop["line"]), prop["msg"].strip()
        return self.cex

    def run(self, binary, inputs, seed=None, backtrace="0"):
        return run(binary, inputs, seed, backtrace=backtrace, chooses_status=self.chooses_status)

    def check_failed(self, binary):
        values, line, msg = self.counterexample()
        for _ in range(max(1, self.args.random) if self.random_hasher else 1):
            status, stderr = self.run(binary, values)
            if status != 0:
                break
        panic = PANIC.search(stderr)
        segfault = aborted = False
        if msg == FORGOTTEN:
            if status == 0 or panic or LEAK not in stderr:
                return False, f"inputs {values}: no leak (exit {status})\n{stderr}"
        # ESBMC compiles with -Cpanic=abort, so the first panic ends the run;
        # natively, a destructor panicking while that panic unwinds aborts, and
        # a failed unsafe-precondition check aborts without unwinding.
        elif status == SIGSEGV and msg.startswith("dereference failure"):
            segfault = True
        elif status == SIGABRT and msg == ABORT and not panic and OVERFLOWED not in stderr:
            aborted = True
        elif not panic or (status != 101 and CLEANUP_ABORT not in stderr
                           and NON_UNWINDING not in stderr):
            return False, f"inputs {values}: no panic (exit {status})\n{stderr}"
        used = ECHO.findall(stderr)
        values = [{"true": "1", "false": "0"}.get(v, v) for v in values]
        # The havoc of a loop with an invariant also draws values after them, and so
        # does a call that its contract replaces.
        # A fixture marked `esbmc-oracle: enclosure draws` calls library
        # functions the frontend models as an enclosure, or stores a float in a
        # union; ESBMC draws the results, or the bits of a NaN, after the
        # inputs, and natively the library or the hardware computes them.
        if self.invariants or self.contracts or ENCLOSURE_DRAWS in (self.dir / self.source).read_text():
            values = values[:len(used)]
        if len(used) != len(values) or not all(
                same_input(ty, {"true": "1", "false": "0"}.get(v, v), expected)
                for (ty, v), expected in zip(used, values)):
            return False, f"replay consumed {used}, counterexample has {values}"
        if msg == FORGOTTEN:
            return True, f"inputs {values} leak: {LEAK}"
        if segfault:
            return True, f"inputs {values} fault natively (SIGSEGV): {msg}"
        if aborted:
            return True, f"inputs {values} abort natively (SIGABRT)"
        if (self.random_hasher and panic["file"].endswith(f"/{self.source}")
                and int(panic["line"]) >= line):
            return True, (f"inputs {values} may panic at line {panic['line']} with "
                          f"{panic['msg']!r}; ESBMC reported line {line} with {msg!r}")
        # A library panic without #[track_caller] names a line of the library;
        # ESBMC reports the crate's line that called it, the backtrace's
        # innermost frame in the fixture.
        if panic["file"].startswith("/rustc/"):
            _, trace = self.run(binary, values, backtrace="1")
            frame = re.search(rf"/{re.escape(self.source)}:(\d+):\d+$", trace, re.M)
            if frame and int(frame[1]) == line and same_property(panic["msg"], msg):
                return True, f"inputs {values} panic in a call at line {line}: {msg}"
        # ESBMC reports a base case at the loop, not at the invariant.
        if msg in KANI_INVARIANT and panic["msg"] == msg:
            return True, f"inputs {values} break the invariant on entry"
        # ESBMC reports a postcondition, and the precondition of a call through a
        # pointer, at the first clause of the contract.
        if msg in MESSAGES and panic["msg"] == msg and (msg == MESSAGES[1] or int(
                panic["line"]) in self.contracts.lines):
            return True, f"inputs {values} break the {msg.replace(' ', ': ')}"
        if int(panic["line"]) != line or not same_property(panic["msg"], msg):
            return False, (f"inputs {values}: panicked at line {panic['line']} with "
                           f"{panic['msg']!r}; ESBMC reported line {line} with {msg!r}")
        return True, f"inputs {values} panic at line {line}: {msg}"

    def explore(self, binary, full8):
        """Run every input sequence built from domain(); None past --max-runs."""
        runs = feasible = 0
        exhaustive = True
        failures = []
        pending = {}
        with concurrent.futures.ThreadPoolExecutor(self.args.jobs) as pool:
            pending[pool.submit(self.run, binary, [])] = []
            while pending:
                done, _ = concurrent.futures.wait(pending,
                                                  return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    prefix = pending.pop(future)
                    status, stderr = future.result()
                    need = NEED.search(stderr)
                    if status == 3 and need:
                        values, complete = domain(need[1], self.literals, full8)
                        exhaustive &= complete
                        if runs + len(pending) + len(values) > self.args.max_runs:
                            pool.shutdown(cancel_futures=True)
                            return None
                        for v in values:
                            pending[pool.submit(self.run, binary, prefix + [v])] = prefix + [v]
                        continue
                    runs += 1
                    if status == 0:
                        feasible += "esbmc-oracle: infeasible" not in stderr
                    else:
                        failures.append((prefix, status, stderr))
        return runs, feasible, failures, exhaustive

    def check_successful(self, binary):
        """Every bool/u8/i8 sequence if that fits --max-runs, else every
        boundary sequence; random runs unless the first was exhaustive."""
        result = self.explore(binary, True)
        kind = "8-bit exhaustive"
        if result is None:
            result = self.explore(binary, False)
            kind = "8-bit boundary"
            if result is None:
                raise RuntimeError(f"more than {self.args.max_runs} boundary input sequences")
        runs, feasible, failures, exhaustive = result
        if exhaustive and kind == "8-bit exhaustive" and not self.random_hasher:
            kind = "exhaustive"
        else:
            kind += f", wide boundary + {self.args.random} random"
            with concurrent.futures.ThreadPoolExecutor(self.args.jobs) as pool:
                seeds = {
                    pool.submit(self.run, binary, [], seed): seed
                    for seed in range(self.args.random)
                }
                for future in concurrent.futures.as_completed(seeds):
                    status, stderr = future.result()
                    runs += 1
                    if status == 0:
                        feasible += "esbmc-oracle: infeasible" not in stderr
                    else:
                        failures.append((f"seed {seeds[future]}", status, stderr))
        summary = f"{runs} runs ({kind}), {feasible} feasible"
        if failures:
            where, status, stderr = failures[0]
            return False, (f"{summary}; {len(failures)} panicked, first {where} "
                           f"(exit {status}):\n{stderr}")
        if not feasible:
            return False, f"{summary}: no run satisfied the assumptions"
        return True, summary

    def check(self, workdir):
        binary = self.compile(workdir)
        if self.not_inductive:
            return self.check_successful(binary)
        if self.verdict == "FAILED":
            return self.check_failed(binary)
        return self.check_successful(binary)

    def check_kani(self, workdir):
        """Kani's verdict: with contracts to enforce, that of a proof of each, which
        fails if one does."""
        for target in self.contracts.enforced[:-1]:
            ok, detail = self.run_kani(workdir, target, "SUCCESSFUL")
            if not ok and self.verdict == "SUCCESSFUL":
                return ok, detail
            if not ok:
                return self.run_kani(workdir, target, self.verdict)
        return self.run_kani(workdir, (self.contracts.enforced or [None])[-1], self.verdict)

    def run_kani(self, workdir, target, expected):
        text, proof = (self.dir / self.source).read_text(), "#[kani::proof]"
        if self.contracts:
            text, proof = self.contracts.kani(target)
        else:
            text = CLAUSE.sub("", text)
        text = self.extern_functions(text, True)
        text = re.sub(r"esbmc::any_(\w+)\(\)", r"kani::any::<\1>()", text)
        text = text.replace("esbmc::assume", "kani::assume")
        prints = PRINT.search(text)
        flags = ["-Zloop-contracts"] if self.invariants else []
        flags += ["-Zprint-formatting"] if prints else []
        flags += ["-Zfunction-contracts", "-Zstubbing"] if self.contracts else []
        text = LOOP_INVARIANT.sub(
            r"#[kani::loop_invariant(\1)]" if self.invariants else "", text)
        unwind = KANI_UNWIND.get(self.name, KANI_PRINT_UNWIND if prints else None)
        if unwind is None and ONCE.search(text):
            unwind = KANI_ONCE_UNWIND
        attrs = proof + (f" #[kani::unwind({unwind})]" if unwind else "")
        text = re.sub(r"^fn main\(\)", attrs + " fn main()", text, flags=re.M)
        if self.invariants:
            text = KANI_LOOPS + text.replace(f"// {NOT_INDUCTIVE}", "", 1)
        if "dbg!" in text:
            text = KANI_DBG + text
        # Kani names the crate after the file.
        text = re.sub(r"^#!\[crate_name = .*\]$", "", text, flags=re.M)
        # With its own `mod std`, a fixture calls std's function by `::std`.
        name = "::std::process::exit" if "mod std " in text else "std::process::exit"
        if name in text:
            text = KANI_EXIT + text.replace(name, "crate::kani_exit")
        harness = Path(workdir) / f"{self.name}_kani.rs"
        harness.write_text(text)
        env = {**os.environ, "RUSTFLAGS": f"--edition={self.edition()}"}
        proc = subprocess.run([self.args.kani, harness.name, "--harness", "main", *flags],
                              cwd=workdir,
                              env=env,
                              capture_output=True,
                              text=True,
                              check=False,
                              timeout=self.args.esbmc_timeout)
        out = proc.stdout + proc.stderr
        verdict = KANI_VERDICT.search(out)
        if not verdict:
            return False, f"Kani gave no verdict:\n{out[-2000:]}"
        if verdict[1] != expected:
            return False, f"Kani: VERIFICATION {verdict[1]}"
        if expected == "SUCCESSFUL":
            return True, "Kani: VERIFICATION SUCCESSFUL"
        _, line, msg = self.counterexample()
        failed = KANI_FAILED.search(out)
        if not failed:
            return False, f"Kani FAILED without a failed check:\n{out[-2000:]}"
        if msg in KANI_INVARIANT:
            ok = failed["msg"].startswith(KANI_INVARIANT[msg])
            return ok, f"Kani fails {failed['msg']!r}; ESBMC reported {msg!r}"
        # Kani names a clause by its text, or the panic of one.
        panicked = failed["msg"].removeprefix("contract clause panics: ")
        if panicked != failed["msg"] and same_kani_property(panicked, msg):
            return True, f"Kani: {failed['msg']}"
        if msg in MESSAGES:
            of_result = failed["msg"].startswith("|")
            return of_result == (msg == MESSAGES[1]), f"Kani fails the clause {failed['msg']!r}"
        if msg == ABORT and failed["msg"] == KANI_ABORT:
            return True, "Kani fails at the abort"
        if int(failed["line"]) != line or not same_kani_property(failed["msg"], msg):
            return False, (f"Kani failed line {failed['line']} {failed['msg']!r}; "
                           f"ESBMC reported line {line} {msg!r}")
        return True, f"Kani fails the same check at line {line}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--esbmc", required=True, help="ESBMC binary built with the Rust frontend")
    parser.add_argument("--rustc", required=True, help="the pinned nightly rustc")
    parser.add_argument("--esbmc-flag",
                        action="append",
                        default=[],
                        help="extra ESBMC option, e.g. --z3 (repeatable)")
    parser.add_argument("--random", type=int, default=10000, help="seeded runs for wide inputs")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--max-runs",
                        type=int,
                        default=70000,
                        help="input sequences per fixture before giving up")
    parser.add_argument("--kani", help="also compare with this cargo-kani `kani` binary")
    parser.add_argument("--esbmc-timeout", type=int, default=120)
    parser.add_argument("fixtures", nargs="*", help="fixture names (default: all)")
    args = parser.parse_args()
    args.esbmc = str(Path(args.esbmc).resolve())

    names = args.fixtures or sorted(p.parent.name for p in SUITE_DIR.glob("*/test.desc"))
    counts = {"agree": 0, "disagree": 0, "skipped": 0, "kani agree": 0, "kani disagree": 0}
    with tempfile.TemporaryDirectory() as workdir:
        args.rlib = str(Path(workdir) / "libesbmc.rlib")
        args.leak_rlib = str(Path(workdir) / "leak" / "libesbmc.rlib")
        Path(args.leak_rlib).parent.mkdir()
        for rlib, sanitizer in ((args.rlib, []), (args.leak_rlib, ["-Zsanitizer=leak"])):
            subprocess.run([
                args.rustc, *RUSTFLAGS, "--edition=2021", *sanitizer, "--crate-type=rlib",
                "--crate-name=esbmc", "-o", rlib,
                str(ORACLE_DIR / "esbmc.rs")
            ],
                           check=True)
        for name in names:
            try:
                fixture = Fixture(name, args)
            except RuntimeError as e:
                counts["disagree"] += 1
                print(f"DISAGREE {name}: {e}", flush=True)
                continue
            if fixture.verdict is None:
                counts["skipped"] += 1
                print(f"SKIP     {name}: no verdict expected", flush=True)
                continue
            if fixture.abstracted:
                counts["skipped"] += 1
                print(f"SKIP     {name}: only Kani checks it", flush=True)
            else:
                try:
                    ok, detail = fixture.check(workdir)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    ok, detail = False, str(e)
                counts["agree" if ok else "disagree"] += 1
                tag = "AGREE   " if ok else "DISAGREE"
                print(f"{tag} {name} ({fixture.verdict}): {detail}", flush=True)
            if args.kani and not (fixture.leaks and fixture.verdict == "FAILED"):
                try:
                    ok, detail = fixture.check_kani(workdir)
                except (RuntimeError, subprocess.TimeoutExpired) as e:
                    ok, detail = False, str(e)
                counts["kani agree" if ok else "kani disagree"] += 1
                tag = "AGREE   " if ok else "DISAGREE"
                print(f"{tag} {name} ({fixture.verdict}): {detail}", flush=True)
    print(", ".join(f"{v} {k}" for k, v in counts.items()))
    return 1 if counts["disagree"] or counts["kani disagree"] else 0


if __name__ == "__main__":
    sys.exit(main())
