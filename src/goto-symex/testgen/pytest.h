#ifndef CPROVER_GOTO_SYMEX_PYTEST_H
#define CPROVER_GOTO_SYMEX_PYTEST_H

#include <goto-symex/equation/symex_target_equation.h>
#include <util/symtab/namespace.h>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <fstream>

class ieee_floatt;
class smt_convt;

/// Generates pytest test-cases for Python programs
class pytest_generator
{
private:
  std::vector<std::vector<std::string>> test_cases;
  std::vector<std::string> param_names;
  std::string function_name;
  /// The source name of each nondet input, from the unsliced equation.
  std::unordered_map<std::string, std::string> input_names;
  mutable std::mutex data_mutex;

  /// Emit the counterexample as data rather than as a callable test.
  bool values_only = false;

  /// Write either the witness values or the importing test body.
  void write_test_body(
    std::ofstream &file,
    const std::string &module_name,
    const std::string &func_name,
    const std::vector<std::string> &param_names,
    const std::vector<std::vector<std::string>> &test_data) const;

  /// Write the counterexample values as an importable `witness` list.
  void write_witness(
    std::ofstream &file,
    const std::vector<std::string> &param_names,
    const std::vector<std::vector<std::string>> &test_data) const;

  /// Extract function name from SSA steps
  std::string extract_function_name(
    const symex_target_equationt &target,
    smt_convt &smt_conv) const;

  /// Escape string for Python representation
  std::string escape_python_string(const std::string &str) const;

  /// Convert array to Python list representation
  std::string convert_array_to_python_list(const expr2tc &array_expr) const;

  /// Convert struct to Python dict representation
  std::string convert_struct_to_python_dict(const expr2tc &struct_expr) const;

  /// Check if array is a character array (C string)
  bool is_char_array(const expr2tc &array_expr) const;

  /// Convert character array to Python string
  std::string convert_char_array_to_string(const expr2tc &array_expr) const;

  /// Write pytest file header
  void write_file_header(std::ofstream &file, const std::string &original_file)
    const;

  /// Write import statements
  void write_imports(std::ofstream &file, const std::string &module_name) const;

  /// Build comma-separated parameter list string
  static std::string build_param_list(const std::vector<std::string> &params);

  /// Dedup key for a test-case row
  static std::string fingerprint(const std::vector<std::string> &test_case);

  /// Write test data in parametrize format
  void write_test_data(
    std::ofstream &file,
    const std::vector<std::string> &param_names,
    const std::vector<std::vector<std::string>> &test_data) const;

  /// Write a test that runs the module as __main__, each nondet call taking
  /// the next counterexample value in turn.
  void write_replay_test(
    std::ofstream &file,
    const std::string &module_name,
    const std::vector<std::string> &param_names,
    const std::vector<std::vector<std::string>> &test_data) const;

  /// Write test function definition
  void write_test_function(
    std::ofstream &file,
    const std::string &func_name,
    const std::vector<std::string> &param_names) const;

public:
  pytest_generator() = default;

  /// Default directory for --generate-pytest-testcase output, overridable
  /// with --pytest-output-dir (github #6220).
  static constexpr const char *default_output_dir = "esbmc-pytest";

  /// Extract module name from input file path and removes .py extension and
  /// directory
  static std::string extract_module_name(const std::string &input_file);

  /// Generate pytest filename from module name
  static std::string generate_pytest_filename(const std::string &module_name);

  /// Clean up ESBMC internal variable names
  static std::string clean_variable_name(const std::string &name);

  /// A Python literal that reads back as the same float.
  static std::string python_float_literal(const ieee_floatt &value);

  static std::unordered_map<std::string, std::string>
  input_source_names(const symex_target_equationt &target);

  /// Clear collected data (called at start of coverage run)
  void clear();

  /// Record the source names of the inputs of @p eq, before slicing per goal
  /// can drop the steps that copy them.
  void record_input_names(const symex_target_equationt &eq);

  /// Collect test data from a counterexample (called for each CEX in coverage
  /// mode)
  void collect(const symex_target_equationt &target, smt_convt &smt_conv);

  /// Write the collected values alone, as a `witness` list, to @p path.
  void write_values(const std::string &path) const;

  /// Generate pytest file from collected data (called at end of coverage
  /// mode). `file_name` is the bare filename (e.g. "test_foo.py"); the file
  /// is written to output_dir/file_name (github #6220).
  void
  generate(const std::string &output_dir, const std::string &file_name) const;

  /// Single-shot generation for non-coverage mode. `file_name` is the bare
  /// filename; the file is written to output_dir/file_name (github #6220).
  /// Selects the values-only output (see --pytest-values-only).
  void set_values_only(bool enabled)
  {
    values_only = enabled;
  }

  void generate_single(
    const std::string &output_dir,
    const std::string &file_name,
    const symex_target_equationt &target,
    smt_convt &smt_conv,
    const namespacet &ns);

  /// Check if any test cases have been collected
  bool has_tests() const;
};

#endif
