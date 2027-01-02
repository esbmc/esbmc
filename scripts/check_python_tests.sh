#!/bin/bash

cd regression/python

# Activate virtual environment if it exists (from build-with-venv.sh)
# CI builds will have dependencies installed by build.sh, so this is optional
if [ -f "../esbmc-venv/bin/activate" ]; then
    source ../esbmc-venv/bin/activate
fi

all_passed=true
failed_tests=()
test_query="$1"
matched_tests=0
selected_tests=0

# List of directories to ignore
ignored_dirs=(
  "AssertionError1_fail"
  "AssertionError2_fail"
  "branch_coverage-fail"
  "built-in-functions"
  "cover1"
  "cover2"
  "cover3"
  "cover4"
  "cover5"
  "concurrency_fail"
  "threading_thread_skip_join_fail"
  # A data race does not manifest deterministically under CPython, so the
  # _fail expectation (non-zero exit) cannot be checked there.
  "threading_thread_increment_race_no_flag_fail"
  "convert-byte-update2"
  "constants"
  "uint64_pow_fold_recovers"
  "uint64_pow_fold_recovers_fail"
  "irep2_list_eq_uint64"
  "irep2_list_eq_uint64_fail"
  "bytes_param_harness_backing"
  "bytes_param_harness_backing_fail"
  # --function harness: CPython never calls f, so the _fail half exits 0.
  "harness_bytes_param_len_bound_fail"
  "github_12387_fail"
  "github_12388_fail"
  # CPython rejects chr() of a float; the frontend truncates it.
  "irep2_chr_operand"
  # `import importlib` exposes importlib.machinery only when something, such
  # as a site .pth hook, imported it at startup, so CPython may not raise.
  "github_9161_submodule_base_fail"
  "github_9204_submodule_fail"
  "len_bytes_alias_dispatch"
  "len_bytes_alias_dispatch_fail"
  "decimal"
  "decimal_fail"
  "decimal4"
  "decimal4_fail"
  "decimal5"
  "decimal6"
  "decimal6_fail"
  "dict_del12_fail"
  "dict_del13_fail"
  "dict_del14"
  "dict_del14_fail"
  "dict_eq_runtime"
  "dict_splat_symbolic_key"
  "dict_splat_symbolic_key_fail"
  "dict_splat_symbolic_key_mixed"
  "div6_fail"
  "div7_fail"
  "esbmc-assert-no-msg"
  "esbmc-assert"
  "esbmc-assume"
  "github_4629"
  "github_4629_unwind"
  "esbmc-assert"
  "esbmc-assert-no-msg"
  "esbmc-unreachable-args-fail"
  "esbmc-unreachable-dead"
  "esbmc-unreachable-flag-off"
  "esbmc-unreachable-reachable"
  "esbmc-unreachable-truncated-loop"
  "enumerate15"
  "enumerate15_fail"
  "func-no-params-types-fail"
  "function-option-fail"
  "github_6211_function_multi_fail"
  "github_2843_fail"
  "github_2843_4_fail"
  "github_2908_1"
  "github_2908_2"
  "github_2993_fail"
  "github_2993_2_fail"
  "github_3012_3_fail"
  "github_3090_4"
  "github_3090_4_fail"
  "github_3090_5"
  "github_3090_5_fail"
  "github_3313_3"
  "github_3337_2"
  "github_3337_3"
  "github_3337_4"
  "github_3560"
  "github_3560_1"
  "github_3560_3"
  "github_3560_4"
  "github_3563_2"
  "github_3563_3"
  "github_3769"
  "github_4149"
  "github_4548_floordiv_call_arg"
  "github_4548_floordiv_negative"
  "github_4581"
  "github_4756"
  "github_4756_fail"
  "github_4831"
  "github_4668"
  "github_4666_2d"
  "github_4666_shape"
  "github_5102_nested_list_copy"
  "github_5937_fail"
  "torch_mm_allclose"
  "global"
  "infer-func-no-return_fail"
  "integer_squareroot_fail"
  "int_from_bytes"
  "input"
  "input2"
  "input3"
  "input5"
  "input6"
  "github_7377_input_len"
  # input() reads stdin, which this check does not provide: EOFError.
  "github_9955_input_len_bytes"
  "str_char_receiver_bv_dispatch"
  "github_9955_input_len_bytes_fail"
  "github_9955_input_len_ir"
  "github_10455_input_claims"
  "github_10455_input_len"
  "github_10455_input_len_fail"
  "list_str_buffer_width"
  "list_str_buffer_width_fail"
  "str_str_arith_typeerror_fail"
  "harness_os_listdir"
  "github_3712"
  "github_3713"
  "github_3713_1"
  "github_3713_2"
  "github_3714"
  "insertion_fail"
  "insertion3_fail"
  "jpl"
  "jpl_1"
  "list9"
  "list10"
  "list15_fail"
  "list-repetition-symbolic"
  "loop-invariant"
  "loop-invariant2"
  "min_max_3_fail"
  "missing-return_fail"
  "missing-return7_fail"
  "missing-return8_fail"
  "missing-return9_fail"
  "missing-return10_fail"
  "missing-return11_fail"
  "missing-return12_fail"
  "missing-return13_fail"
  "missing-return14_fail"
  "neural-net_fail"
  "problem1_fail"
  "random1"
  "random1-fail"
  "random2-fail"
  "random6_fail"
  "range19-fail"
  "ternary_symbolic"
  "threading_thread_increment_race_fail"
  "threading_thread_increment_race_no_flag_fail"
  "threading_thread_race_fail"
  "threading_thread_subclass_func_scope_race_fail"
  "threading_thread_subclass_race_fail"
  "threading_thread_subclass_run_assert_fail"
  "try-fail"
  "verifier-assume"
  "while-random-fail"
  "while-random-fail2"
  "while-random-fail3"
  "github_3181_fail"
  "incremental-smt-loop-off"
  "incremental-smt-loop-on"
  "incremental-smt-assert-pass"
  "type-annotation-check"
  "type-annotation-generics-fail"
  "string-char-symbolic-success"
  "string-symbolic-1"
  "string-symbolic-2"
  "string-symbolic-3"
  "string-symbolic-4"
  "string-symbolic-7"
  "string-symbolic-8"
  "complex_str_nonconstant"
  "dataclass_factory_kwarg_ignored"
  "harness_time_monotonic"
  "harness_time_monotonic_fail"
  # Top-level relative imports (`from . import X`) cannot run as a bare
  # `python3 main.py` script -- CPython raises "attempted relative import with
  # no known parent package" regardless of file layout. These exercise ESBMC's
  # relative-import handling and are validated via the ESBMC regression harness.
  "github_6281"
  "github_6281_used"
  "github_6281_fail"
  # These end with an exception outside their --python-check-exceptions
  # family (ValueError, NameError), which the ESBMC run reports nothing for,
  # so CPython exits non-zero although ESBMC verifies SUCCESSFUL.
  "reraise_handler_var_reassigned"
  "reraise_handler_var_shadowed"
  # ESBMC refuses this program (test.desc expects an ERROR); CPython raises
  # the TypeError of int() on an Enum member.
  "irep2_lambda_enum_named_like_optional_unsupported"
  # The scikit-learn model refuses fit, multiclass models, float classes_, an
  # intercept_ array or a 2-D coef_ for LinearRegression, and comparing a
  # prediction or taking its truth value, all of which scikit-learn supports.
  "sklearn_fit_fail"
  "sklearn_logistic_float_classes_fail"
  "sklearn_linear_intercept_array_fail"
  "sklearn_predict_array_eq_fail"
  "sklearn_decision_function_truth_fail"
  "sklearn_linear_coef_2d_fail"
  # Under CPython the score's sign depends on the BLAS kernel's summation
  # order, so the _fail half fails only on some libraries and CPUs.
  "sklearn_logistic_order_fail"
  # CPython runs it to the end; ESBMC refuses the arithmetic on a lost type.
  "irep2_erased_int_operand_fail"
)

# Prefixes for ESBMC-specific regression directories that are not suitable for
# direct CPython execution in this smoke check (they are validated via ESBMC).
ignored_prefixes=(
  "github_4666_"
  "github_4668_"
  "harness_numpy_"
  "harness_torch_"
)
# Use virtual environment's python if activated
# Otherwise, on macOS use Python 3.12 (matching build.sh which installs python@3.12)
if [ -n "$VIRTUAL_ENV" ]; then
  PYTHON_CMD="python"
elif [[ "$OSTYPE" == "darwin"* ]] && command -v python3.12 &> /dev/null; then
  PYTHON_CMD="python3.12"
else
  PYTHON_CMD="python3"
fi

# The scikit-learn model's tests run against scikit-learn where it is installed.
if ! $PYTHON_CMD -c "import sklearn" > /dev/null 2>&1; then
  ignored_prefixes+=("sklearn_")
fi

# The CI runtime does not install numpy.
has_numpy=true
if ! $PYTHON_CMD -c "import numpy" > /dev/null 2>&1; then
  has_numpy=false
fi

for dir in */; do
  # Remove trailing slash
  dir="${dir%/}"

  # Skip if main.py does not exist
  if [ ! -f "$dir/main.py" ]; then
    continue
  fi

  # Query mode: run only tests whose directory name contains the query
  # (case-insensitive).
  if [ -n "$test_query" ]; then
    if ! echo "$dir" | grep -qiF -- "$test_query"; then
      continue
    fi
    matched_tests=$((matched_tests + 1))
  fi

  # Skip tests that use ESBMC verification intrinsics. Names like __ESBMC_*,
  # __VERIFIER_* and nondet_* are not defined in CPython, so the test raises
  # NameError under direct execution and can only be validated via ESBMC.
  # Detecting them by content means an intrinsic-using test no longer needs a
  # manual ignore-list entry (e.g. github_5104, github_5105).
  #
  # Comments are stripped first: a test that only *mentions* an intrinsic while
  # calling none is plain Python, and matching the mention skipped it silently
  # -- 22 tests were being reported as "expected" without ever being run.
  if sed 's/#.*//' "$dir/main.py" |
    grep -qE '__ESBMC|__VERIFIER_|nondet_'; then
    echo "🚫 IGNORED: $dir (uses ESBMC intrinsics, not runnable under CPython)"
    continue
  fi

  # Without numpy a test that imports it stops there, which would even pass a
  # _fail test.
  if ! $has_numpy &&
    grep -qE '^[[:space:]]*(import|from)[[:space:]]+numpy' "$dir/main.py"; then
    echo "🚫 IGNORED: $dir (imports numpy, which is not installed)"
    continue
  fi

  # Always keep legacy ignore behavior, with or without query mode.
  if echo "$dir" | grep -iq 'nondet'; then
    echo "🚫 IGNORED: $dir (contains 'nondet')"
    continue
  fi

  for prefix in "${ignored_prefixes[@]}"; do
    if [[ "$dir" == "$prefix"* ]]; then
      echo "🚫 IGNORED: $dir (ESBMC-only regression prefix)"
      continue 2
    fi
  done

  for ignored in "${ignored_dirs[@]}"; do
    if [[ "$dir" == "$ignored" ]]; then
      echo "🚫 IGNORED: $dir (in ignore list)"
      continue 2  # Skip this iteration of the outer loop
    fi
  done

  selected_tests=$((selected_tests + 1))

  echo ">>> Testing $dir"

  runs=1
  # A random draw makes one CPython run a coin flip, so a _fail test must raise
  # in some run and any other test must exit 0 in all of them.
  if grep -qE '^[[:space:]]*(import random|from random import)' "$dir/main.py"; then
    runs=30
  fi
  result=0
  for ((run = 0; run < runs && result == 0; run++)); do
    (cd "$dir" && $PYTHON_CMD main.py > /dev/null 2>&1)
    result=$?
  done

  if [[ "$dir" == *fail* ]]; then
    if [ $result -eq 0 ]; then
      echo "❌ $dir: expected to fail, but executed successfully (exit 0)"
      failed_tests+=("$dir")
    else
      echo "✅ $dir: failed as expected (exit $result)"
    fi
  else
    if [ $result -eq 0 ]; then
      echo "✅ $dir: executed successfully (exit 0)"
    else
      echo "❌ $dir: expected to succeed, but failed (exit $result)"
      failed_tests+=("$dir")
    fi
  fi
done

if [ -n "$test_query" ] && [ $matched_tests -eq 0 ]; then
  echo "❌ No tests matched query: $test_query"
  exit 1
fi

if [ -n "$test_query" ] && [ $matched_tests -gt 0 ] && [ $selected_tests -eq 0 ]; then
  echo "⚠️ Query matched tests, but all matches were ignored."
  exit 0
fi

if [ ${#failed_tests[@]} -eq 0 ]; then
  echo -e "\n✅ All tests behaved as expected."
  exit 0
else
  echo -e "\n❌ Some tests did not behave as expected."
  echo "Failed tests:"
  for test in "${failed_tests[@]}"; do
    echo " - $test"
  done
  exit 1
fi

cd -
