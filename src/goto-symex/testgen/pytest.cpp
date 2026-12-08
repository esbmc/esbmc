#include <goto-symex/testgen/pytest.h>
#include <goto-symex/equation/slice.h>
#include <goto-symex/testgen/test_gen_guard.h>
#include <ac_config.h>
#include <irep2/irep2.h>
#include <irep2/irep2_expr.h>
#include <solvers/smt/smt_conv.h>
#include <util/lang/c_types.h>
#include <util/message/message.h>
#include <util/config/config.h>
#include <boost/date_time/posix_time/posix_time.hpp>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <map>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

// The entry Python file: the first positional file on the command line.
// config.options.get_option("input-file") only ever holds the *last*
// positional file (optionst's option_map is single-valued and each
// positional arg overwrites the previous one), which named the wrong
// module whenever more than one .py file was passed (github #6211).
// config.args preserves the full, correctly ordered file list.
static std::string entry_python_file()
{
  if (!config.args.empty())
    return config.args.front();
  return config.options.get_option("input-file");
}

std::string pytest_generator::extract_module_name(const std::string &input_file)
{
  std::string module_name = input_file;

  // Remove .py extension
  size_t dot_pos = module_name.rfind(".py");
  if (dot_pos != std::string::npos && dot_pos < module_name.size())
    module_name.resize(dot_pos);

  // Remove directory path
  size_t slash_pos = module_name.rfind("/");
  if (slash_pos != std::string::npos)
    module_name = module_name.substr(slash_pos + 1);

  return module_name;
}

std::string
pytest_generator::generate_pytest_filename(const std::string &module_name)
{
  return "test_" + module_name + ".py";
}

namespace
{
/// Scope of a GOTO function that belongs to nondet.py's collection builders.
/// The builders are monomorphic (`_nondet_list_int`, `_nondet_dict_str_float`,
/// ...), so a prefix match replaces the old exact match on `nondet_list` /
/// `nondet_dict` (esbmc/esbmc#7575).
struct nondet_model_scopet
{
  bool size = false;
  bool list = false;
  bool dict = false;
  /// Key type of a `_nondet_dict_<key>_<value>` builder: "int", "str" or
  /// "bool", empty outside one. The builders use concrete keys, so nothing
  /// nondet records them and the rendered literal has to be typed from here.
  std::string dict_key_kind;

  bool any() const
  {
    return size || list || dict;
  }
};

/// Upper bound on entries rendered into a generated dict literal. The count
/// comes from a solver model, so it is clamped here rather than trusting the
/// operational model's own size assumption.
constexpr size_t max_generated_dict_entries = 128;

nondet_model_scopet classify_nondet_model(const std::string &function_name)
{
  std::string base = function_name;
  const size_t sep_pos = base.rfind("::");
  if (sep_pos != std::string::npos)
    base = base.substr(sep_pos + 2);

  nondet_model_scopet scope;
  // `_nondet_dict_size` sizes a dict, so it is both a size helper and dict
  // scope; it must be matched before the `_nondet_dict_` builder prefix.
  if (base == "_nondet_dict_size")
  {
    scope.size = true;
    scope.dict = true;
  }
  else if (base == "_nondet_size" || base == "__ESBMC_tlist_nondet_size")
    scope.size = true;
  else if (
    base.rfind("_nondet_list_", 0) == 0 || base == "nondet_list" ||
    base == "__ESBMC_tlist_nondet_push")
    scope.list = true;
  else if (base.rfind("_nondet_dict_", 0) == 0 || base == "nondet_dict")
  {
    scope.dict = true;
    const std::string suffix = base.substr(std::strlen("_nondet_dict_"));
    for (const char *kind : {"int", "str", "bool"})
      if (suffix.rfind(kind, 0) == 0)
        scope.dict_key_kind = kind;
  }
  return scope;
}
} // namespace

// Refuse to clobber a file we did not generate ourselves (github #6220, same
// guard as --generate-ctest-testcase's #6214 fix). `file_path` is the full
// path (output directory + filename) the caller is about to write.
static bool begin_pytest_generation(const std::filesystem::path &file_path)
{
  const std::filesystem::path &out_dir = file_path.parent_path();
  if (!out_dir.empty())
  {
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec)
    {
      log_error("cannot create {}: {}", out_dir.string(), ec.message());
      return false;
    }
  }
  return can_write_all({file_path}, "--pytest-output-dir");
}

std::string pytest_generator::clean_variable_name(const std::string &name)
{
  std::string var_name = name;

  size_t dollar_pos = var_name.rfind('$');
  if (dollar_pos != std::string::npos && dollar_pos > 0)
  {
    // Check if this looks like an internal symbol (contains multiple $)
    size_t first_dollar = var_name.find('$');
    if (first_dollar != dollar_pos)
    {
      // Multiple $ signs - this is likely an internal symbol, extract the
      // meaningful part For "python_converter::test.py:9$nondet_str$15",
      // extract "nondet_str"
      size_t start = first_dollar + 1;
      size_t end = var_name.rfind('$');
      if (end > start)
        var_name = var_name.substr(start, end - start);
    }
  }

  // Remove everything before the last '@' (Python mangling)
  size_t at_pos = var_name.rfind('@');
  if (at_pos != std::string::npos)
    var_name = var_name.substr(at_pos + 1);

  // Drop the renaming suffixes: `!` level 0, `&` level 1, `#` level 2 and
  // `?`. Under --ir a global's name has no `!` part (#11175).
  const size_t suffix_pos = var_name.find_first_of("!?&#");
  if (suffix_pos != std::string::npos)
    var_name.resize(suffix_pos);

  // Remove "c::main::" prefix if present
  if (has_prefix(var_name, "c::main::"))
    var_name = var_name.substr(9);

  // Remove "python_converter::" prefix if present
  size_t converter_pos = var_name.find("python_converter::");
  if (converter_pos != std::string::npos)
    var_name = var_name.substr(converter_pos + 18);

  // Remove file paths and line numbers (e.g., "test.py:9:")
  size_t colon_pos = var_name.find(".py:");
  if (colon_pos != std::string::npos)
  {
    // Find the next part after the line number
    size_t next_part = var_name.find(':', colon_pos + 4);
    if (next_part != std::string::npos)
      var_name = var_name.substr(next_part + 1);
  }

  return var_name;
}

std::string pytest_generator::extract_function_name(
  const symex_target_equationt &target,
  smt_convt &smt_conv) const
{
  // List of functions to skip (C library and ESBMC internal functions)
  static const std::vector<std::string> skip_functions = {
    "strcmp",
    "strlen",
    "strcpy",
    "strcat",
    "memcpy",
    "memset",
    "memmove",
    "malloc",
    "calloc",
    "realloc",
    "free",
    "printf",
    "scanf",
    "sprintf",
    "snprintf",
    "__ESBMC_main",
    "python_user_main",
    "python_init",
  };

  std::string best_candidate;

  // extract function name from SSA steps
  for (auto const &SSA_step : target.SSA_steps)
  {
    if (SSA_step.ignore || !smt_conv.l_get(SSA_step.guard).is_true())
      continue;

    if (SSA_step.source.pc->location.function() != "")
    {
      std::string full_func =
        SSA_step.source.pc->location.function().as_string();

      // Remove "c::" prefix for comparison
      std::string func_to_check = full_func;
      if (has_prefix(func_to_check, "c::"))
        func_to_check = func_to_check.substr(3);

      // Skip internal functions
      if (
        has_prefix(full_func, "python_") || has_prefix(full_func, "__ESBMC_") ||
        has_prefix(full_func, "__VERIFIER_") ||
        has_prefix(func_to_check, "nondet_") ||
        has_prefix(
          func_to_check, "__") || // Skip all double-underscore functions
        has_prefix(func_to_check, "_nondet_"))
        continue;

      // Skip C library functions
      bool should_skip = false;
      for (const auto &skip_func : skip_functions)
      {
        if (func_to_check == skip_func || full_func == "c::" + skip_func)
        {
          should_skip = true;
          break;
        }
      }

      if (should_skip)
        continue;

      // This looks like a user function - save it
      // Prefer the first non-internal function we find
      if (best_candidate.empty())
      {
        // Clean up function name (remove "c::" prefix if present)
        if (has_prefix(full_func, "c::"))
          best_candidate = full_func.substr(3);
        else
          best_candidate = full_func;
      }
    }
  }

  return best_candidate;
}

std::string
pytest_generator::convert_float_to_python(const std::string &c_float) const
{
  // Convert C-style float representations to Python format
  // C style: +NAN, -NAN, +INF, -INF, +INFINITY, -INFINITY
  // Python: float('nan'), float('inf'), float('-inf')

  std::string upper = c_float;
  // Convert to uppercase for case-insensitive comparison
  for (char &c : upper)
    c = std::toupper(c);

  // Check for NaN
  if (upper.find("NAN") != std::string::npos)
    return "float('nan')";

  // Check for positive infinity
  if (
    upper.find("+INF") != std::string::npos ||
    (upper.find("INF") != std::string::npos && upper[0] != '-'))
    return "float('inf')";

  // Check for negative infinity
  if (upper.find("-INF") != std::string::npos)
    return "float('-inf')";

  // Regular float - return as-is
  return c_float;
}

std::string pytest_generator::escape_python_string(const std::string &str) const
{
  std::string result;
  result.reserve(str.size() + 10); // Reserve extra space for escapes

  for (char c : str)
  {
    switch (c)
    {
    case '\n':
      result += "\\n";
      break;
    case '\r':
      result += "\\r";
      break;
    case '\t':
      result += "\\t";
      break;
    case '\\':
      result += "\\\\";
      break;
    case '\"':
      result += "\\\"";
      break;
    case '\'':
      result += "\\'";
      break;
    case '\0':
      result += "\\0";
      break;
    default:
      // For printable ASCII characters, add as-is
      if (c >= 32 && c <= 126)
      {
        result += c;
      }
      else
      {
        // For non-printable characters, use hex escape
        char buf[5];
        snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned char>(c));
        result += buf;
      }
      break;
    }
  }

  return result;
}

bool pytest_generator::is_char_array(const expr2tc &array_expr) const
{
  if (!is_constant_array2t(array_expr))
    return false;

  const constant_array2t &arr = to_constant_array2t(array_expr);

  // Check if all elements are integers (char values) in the valid range
  // and the array ends with a null terminator (0)
  if (arr.datatype_members.empty())
    return false;

  // Check if the last element is 0 (null terminator)
  const expr2tc &last_elem = arr.datatype_members.back();
  if (is_constant_int2t(last_elem))
  {
    BigInt value = to_constant_int2t(last_elem).value;
    if (value == 0)
    {
      // All elements should be int (char) type
      for (const auto &elem : arr.datatype_members)
      {
        if (!is_constant_int2t(elem))
          return false;
      }
      return true;
    }
  }

  return false;
}

std::string
pytest_generator::convert_char_array_to_string(const expr2tc &array_expr) const
{
  if (!is_constant_array2t(array_expr))
    return "\"\"";

  const constant_array2t &arr = to_constant_array2t(array_expr);
  std::string result;

  // Convert character array to string (stop at null terminator or any
  // negative value)
  for (const auto &elem : arr.datatype_members)
  {
    if (!is_constant_int2t(elem))
      continue;

    BigInt value = to_constant_int2t(elem).value;

    // Stop at null terminator or invalid chars
    if (value == 0 || value < 0)
      break;

    // Only include 7-bit ASCII; non-ASCII bytes are dropped
    if (value > 0 && value <= 127)
    {
      result += static_cast<char>(value.to_int64());
    }
  }

  // Escape the string and wrap in quotes
  return "\"" + escape_python_string(result) + "\"";
}

std::string
pytest_generator::convert_array_to_python_list(const expr2tc &array_expr) const
{
  if (!is_constant_array2t(array_expr))
    return "[]"; // Return empty list for non-array types

  const constant_array2t &arr = to_constant_array2t(array_expr);
  std::string result = "[";

  bool first = true;
  for (const auto &elem : arr.datatype_members)
  {
    if (!first)
      result += ", ";
    first = false;

    // Recursively convert each element based on its type
    if (is_constant_int2t(elem))
    {
      result += integer2string(to_constant_int2t(elem).value);
    }
    else if (is_constant_floatbv2t(elem))
    {
      std::string c_float =
        to_constant_floatbv2t(elem).value.to_ansi_c_string();
      result += convert_float_to_python(c_float);
    }
    else if (is_constant_bool2t(elem))
    {
      result += to_constant_bool2t(elem).value ? "True" : "False";
    }
    else if (is_constant_string2t(elem))
    {
      std::string raw_str = to_constant_string2t(elem).value.as_string();
      result += "\"" + escape_python_string(raw_str) + "\"";
    }
    else if (is_constant_array2t(elem))
    {
      // Nested list
      result += convert_array_to_python_list(elem);
    }
    else if (is_constant_struct2t(elem))
    {
      // Nested dict
      result += convert_struct_to_python_dict(elem);
    }
    else
    {
      // Unsupported type - use None
      result += "None";
    }
  }

  result += "]";
  return result;
}

std::string pytest_generator::convert_struct_to_python_dict(
  const expr2tc &struct_expr) const
{
  if (!is_constant_struct2t(struct_expr))
    return "{}"; // Return empty dict for non-struct types

  const constant_struct2t &strct = to_constant_struct2t(struct_expr);

  // Python dicts in ESBMC are represented as structs with two members:
  // - keys (list)
  // - values (list)
  if (strct.datatype_members.size() != 2)
  {
    // Not a Python dict structure, return empty dict
    return "{}";
  }

  const expr2tc &keys_expr = strct.datatype_members[0];
  const expr2tc &values_expr = strct.datatype_members[1];

  // Both keys and values should be arrays
  if (!is_constant_array2t(keys_expr) || !is_constant_array2t(values_expr))
    return "{}";

  const constant_array2t &keys = to_constant_array2t(keys_expr);
  const constant_array2t &values = to_constant_array2t(values_expr);

  // Keys and values should have the same length
  if (keys.datatype_members.size() != values.datatype_members.size())
    return "{}";

  std::string result = "{";
  bool first = true;

  for (size_t i = 0; i < keys.datatype_members.size(); ++i)
  {
    if (!first)
      result += ", ";
    first = false;

    const expr2tc &key = keys.datatype_members[i];
    const expr2tc &value = values.datatype_members[i];

    // Convert key
    std::string key_str;
    if (is_constant_int2t(key))
    {
      key_str = integer2string(to_constant_int2t(key).value);
    }
    else if (is_constant_string2t(key))
    {
      std::string raw_str = to_constant_string2t(key).value.as_string();
      key_str = "\"" + escape_python_string(raw_str) + "\"";
    }
    else if (is_constant_bool2t(key))
    {
      key_str = to_constant_bool2t(key).value ? "True" : "False";
    }
    else
    {
      key_str = "None";
    }

    // Convert value
    std::string value_str;
    if (is_constant_int2t(value))
    {
      value_str = integer2string(to_constant_int2t(value).value);
    }
    else if (is_constant_floatbv2t(value))
    {
      std::string c_float =
        to_constant_floatbv2t(value).value.to_ansi_c_string();
      value_str = convert_float_to_python(c_float);
    }
    else if (is_constant_bool2t(value))
    {
      value_str = to_constant_bool2t(value).value ? "True" : "False";
    }
    else if (is_constant_string2t(value))
    {
      std::string raw_str = to_constant_string2t(value).value.as_string();
      value_str = "\"" + escape_python_string(raw_str) + "\"";
    }
    else if (is_constant_array2t(value))
    {
      // Nested list
      value_str = convert_array_to_python_list(value);
    }
    else if (is_constant_struct2t(value))
    {
      // Nested dict
      value_str = convert_struct_to_python_dict(value);
    }
    else
    {
      value_str = "None";
    }

    result += key_str + ": " + value_str;
  }

  result += "}";
  return result;
}

void pytest_generator::write_file_header(
  std::ofstream &file,
  const std::string &original_file) const
{
  file << "# Auto-generated by ESBMC " << ESBMC_VERSION << "\n";
  file << "# Original file: " << original_file << "\n";
  file << "# Generated: "
       << boost::posix_time::to_simple_string(
            boost::posix_time::microsec_clock::universal_time())
       << "\n\n";
}

void pytest_generator::write_imports(
  std::ofstream &file,
  const std::string &module_name) const
{
  file << "from " << module_name << " import *\n";
  file << "import pytest\n\n";
}

std::string
pytest_generator::build_param_list(const std::vector<std::string> &params)
{
  std::string param_list;
  for (size_t i = 0; i < params.size(); ++i)
  {
    if (i > 0)
      param_list += ",";
    param_list += params[i];
  }
  return param_list;
}

void pytest_generator::write_test_data(
  std::ofstream &file,
  const std::vector<std::string> &param_names,
  const std::vector<std::vector<std::string>> &test_data) const
{
  std::string param_list = build_param_list(param_names);
  file << "@pytest.mark.parametrize(\"" << param_list << "\", [\n";

  bool single_param = (param_names.size() == 1);

  for (const auto &test_case : test_data)
  {
    if (single_param)
    {
      file << "    " << test_case[0] << ",\n";
    }
    else
    {
      file << "    (";
      for (size_t i = 0; i < test_case.size(); ++i)
      {
        if (i > 0)
          file << ", ";
        file << test_case[i];
      }
      file << "),\n";
    }
  }

  file << "])\n";
}

void pytest_generator::write_witness(
  std::ofstream &file,
  const std::vector<std::string> &param_names,
  const std::vector<std::vector<std::string>> &test_data) const
{
  file << "# Counterexample values recorded by ESBMC.\n";
  file << "# Importing the program would re-run it, and its nondet\n";
  file << "# intrinsics do not exist under CPython, so this file records the\n";
  file << "# witness instead of calling back into the program.\n\n";
  file << "witness = [\n";

  for (const auto &test_case : test_data)
  {
    file << "    {";
    const size_t count = std::min(test_case.size(), param_names.size());
    for (size_t i = 0; i < count; ++i)
    {
      if (i > 0)
        file << ", ";
      file << "\"" << param_names[i] << "\": " << test_case[i];
    }
    file << "},\n";
  }

  file << "]\n";
}

/// Writes the body of a generated file: either the counterexample values on
/// their own, or the importing test that calls back into the program.
void pytest_generator::write_test_body(
  std::ofstream &file,
  const std::string &module_name,
  const std::string &func_name,
  const std::vector<std::string> &param_names,
  const std::vector<std::vector<std::string>> &test_data) const
{
  if (values_only)
  {
    write_witness(file, param_names, test_data);
    return;
  }

  write_imports(file, module_name);
  write_test_data(file, param_names, test_data);
  write_test_function(file, func_name, param_names);
}

void pytest_generator::write_replay_test(
  std::ofstream &file,
  const std::string &module_name,
  const std::vector<std::string> &param_names,
  const std::vector<std::vector<std::string>> &test_data) const
{
  file << "from collections import deque\n";
  file << "import builtins\n";
  file << "import runpy\n";
  file << "import pytest\n\n";
  file << "NONDET = (\"nondet_int\", \"nondet_float\", \"nondet_bool\", "
          "\"nondet_str\",\n";
  file << "          \"nondet_bytes\", \"nondet_list\", \"nondet_dict\")\n\n";
  file << "def assume(cond):\n";
  file << "    if not cond:\n";
  file << "        pytest.skip(\"the replay leaves the verified path\")\n\n";
  write_test_data(file, param_names, test_data);

  const std::string param_list = build_param_list(param_names);
  file << "def test_" << module_name << "(monkeypatch, " << param_list
       << "):\n";
  file << "    \"\"\"Replays " << module_name
       << " with the counterexample's nondet values\"\"\"\n";
  file << "    values = deque([" << param_list << "])\n";
  file << "    for name in NONDET:\n";
  file << "        monkeypatch.setattr(builtins, name, "
          "lambda *args: values.popleft(),\n";
  file << "                            raising=False)\n";
  file << "    monkeypatch.setattr(builtins, \"__ESBMC_assume\", assume, "
          "raising=False)\n";
  file << "    runpy.run_module(\"" << module_name
       << "\", run_name=\"__main__\")\n";
}

void pytest_generator::write_test_function(
  std::ofstream &file,
  const std::string &func_name,
  const std::vector<std::string> &param_names) const
{
  std::string param_list = build_param_list(param_names);

  file << "def test_" << func_name << "(" << param_list << "):\n";
  file << "    \"\"\"Auto-generated test cases for " << func_name << "\"\"\"\n";

  if (!func_name.empty() && func_name != "coverage")
  {
    // Generate actual function call
    file << "    " << func_name << "(" << param_list << ")\n\n";
  }
  else
  {
    // Fallback if we couldn't determine the function name
    file << "    # Could not determine function name\n";
    file << "    pass\n\n";
  }
}

void pytest_generator::clear()
{
  std::lock_guard<std::mutex> lock(data_mutex);
  test_cases.clear();
  param_names.clear();
  function_name.clear();
  input_names.clear();
}

void pytest_generator::record_input_names(const symex_target_equationt &eq)
{
  const auto names = input_source_names(eq);
  std::lock_guard<std::mutex> lock(data_mutex);
  input_names.insert(names.begin(), names.end());
}

/// Whether @p name says nothing of the input: empty, or the temporary a
/// nondet_T() call fills.
static bool is_generic_input_name(const std::string &name)
{
  static const std::unordered_set<std::string> generic = {
    "",
    "nondet_str",
    "nondet_list",
    "nondet_dict",
    "nondet_int",
    "nondet_float",
    "nondet_bool"};
  return generic.count(name) != 0;
}

/// The name of the first variable or parameter each nondet symbol is copied
/// into. nondet_int() fills a `$nondet_int$` temporary first (#9923), so the
/// step that draws the value names only the temporary (#10009).
std::unordered_map<std::string, std::string>
pytest_generator::input_source_names(const symex_target_equationt &target)
{
  // The nondet symbol each symbol was last assigned, by its unrenamed name.
  std::unordered_map<std::string, std::string> origin;
  std::unordered_map<std::string, std::string> names;
  for (const auto &step : target.SSA_steps)
  {
    // A step sliced away from this path still names the input.
    if (!step.is_assignment() || !is_symbol2t(step.lhs))
      continue;
    const expr2tc source = symex_slicet::get_nondet_symbol(step.rhs);
    if (!source || !is_symbol2t(source))
      continue;
    const std::string source_name = to_symbol2t(source).thename.as_string();
    std::string nondet = source_name;
    if (!has_prefix(source_name, "nondet$"))
    {
      const auto it = origin.find(source_name);
      if (it == origin.end())
        continue;
      nondet = it->second;
    }
    const symbol2t &lhs = to_symbol2t(step.lhs);
    origin[lhs.thename.as_string()] = nondet;
    const std::string name = clean_variable_name(lhs.get_symbol_name());
    if (!is_generic_input_name(name))
      names.emplace(nondet, name);
  }
  return names;
}

void pytest_generator::collect(
  const symex_target_equationt &target,
  smt_convt &smt_conv)
{
  std::vector<std::string> current_params;
  std::vector<std::string> current_param_names;
  std::unordered_set<std::string> seen_nondets;

  // Track nondet_list/nondet_dict components for building composite values
  // We collect size values and element values separately, then combine them
  std::vector<std::pair<std::string, BigInt>>
    list_sizes;                   // (nondet_symbol, size_value)
  std::vector<BigInt> dict_sizes; // entry counts from a dict builder
  std::vector<std::pair<std::string, std::string>>
    list_elems; // (nondet_symbol, elem_value_str)
  std::vector<std::pair<std::string, std::string>>
    dict_keys; // (nondet_symbol, key_value_str)
  // Key type of the builder that produced this dict. The builders use concrete
  // keys, so no nondet symbol records them and `dict_keys` stays empty for
  // every key type -- the rendered literal has to be typed from here.
  std::string dict_key_kind;
  std::vector<std::pair<std::string, std::string>>
    dict_values; // (nondet_symbol, value_value_str)

  // Extract function name if not already set
  std::string extracted_func_name;
  if (function_name.empty())
    extracted_func_name = extract_function_name(target, smt_conv);

  // Extract nondet values from counterexample
  int checked_assignments = 0;
  int found_nondets = 0;
  std::unordered_map<std::string, std::string> source_names =
    input_source_names(target);
  {
    // Slicing for one goal may drop the step that copies an input, so the
    // whole equation's names fill the gaps.
    std::lock_guard<std::mutex> lock(data_mutex);
    source_names.insert(input_names.begin(), input_names.end());
  }

  for (auto const &SSA_step : target.SSA_steps)
  {
    // A #decl_nondet init (mark_decl_as_non_det) is not a program input.
    if (
      SSA_step.ignore || !smt_conv.l_get(SSA_step.guard).is_true() ||
      SSA_step.source.pc->location.get_bool("#decl_nondet"))
      continue;

    if (SSA_step.is_assignment())
    {
      checked_assignments++;

      // Extract variable name first
      std::string var_name;
      if (is_symbol2t(SSA_step.lhs))
      {
        const symbol2t &lhs_sym = to_symbol2t(SSA_step.lhs);
        var_name = clean_variable_name(lhs_sym.get_symbol_name());
      }

      // Track nondet_list/nondet_dict internal variables to build composite
      // values We need to collect size, elem_type, key_type, value_type to
      // reconstruct lists/dicts
      bool is_list_size = false;
      bool is_list_elem = false;
      bool is_dict_key = false;
      bool is_dict_value = false;
      bool is_dict_size = false;

      if (SSA_step.source.pc->location.function() != "")
      {
        std::string func_name =
          SSA_step.source.pc->location.function().as_string();

        const nondet_model_scopet scope = classify_nondet_model(func_name);
        const bool in_nondet_list = scope.list;
        const bool in_nondet_dict = scope.dict;
        if (!scope.dict_key_kind.empty())
          dict_key_kind = scope.dict_key_kind;

        // Track the role of internal variables. A size helper's only input is
        // the size, which reaches `size` through a temporary since #9923. The
        // builders produce each element from an anonymous `nondet_T()` call, so
        // anything else nondet in scope is an element (a dict's keys are
        // concrete constants, only its values are nondet).
        if (scope.any())
        {
          if (scope.size)
          {
            is_list_size = true;
            is_dict_size = in_nondet_dict;
          }
          else if (in_nondet_list)
            is_list_elem = true;
          else if (in_nondet_dict)
            is_dict_value = true;
        }

        // Skip only loop counters and result variables (not nondet values)
        if (scope.any() && (var_name == "i" || var_name == "result"))
        {
          continue;
        }
      }

      // Also check variable names outside internal functions
      // This handles cases where user passes nondet_int() as argument:
      // e.g., nondet_dict(2, key_type=nondet_int(), value_type=nondet_int())
      // In this case, the nondet assignment happens in user code, not in
      // nondet_dict
      if (!is_list_size && !is_list_elem && !is_dict_key && !is_dict_value)
      {
        if (var_name == "key_type")
          is_dict_key = true;
        else if (var_name == "value_type")
          is_dict_value = true;
        else if (var_name == "elem_type")
          is_list_elem = true;
      }

      // Check if this is a nondet assignment
      auto nondet_expr = symex_slicet::get_nondet_symbol(SSA_step.rhs);
      if (!nondet_expr || !is_symbol2t(nondet_expr))
        continue;

      const symbol2t &sym = to_symbol2t(nondet_expr);
      if (!has_prefix(sym.thename.as_string(), "nondet$"))
        continue;

      // For dict/list components, allow duplicate nondet symbols
      // (key_type and value_type may share the same nondet symbol due to solver
      // optimization)
      bool is_component =
        is_list_size || is_list_elem || is_dict_key || is_dict_value;

      if (seen_nondets.count(sym.thename.as_string()) && !is_component)
        continue;

      if (!seen_nondets.count(sym.thename.as_string()))
      {
        seen_nondets.insert(sym.thename.as_string());
        found_nondets++;
      }

      // Get concrete value
      auto concrete_value = smt_conv.get(nondet_expr);
      std::string value_str;

      if (is_constant_int2t(concrete_value))
      {
        BigInt int_value = to_constant_int2t(concrete_value).value;
        value_str = integer2string(int_value);

        // If this is a list/dict size, store it for later use
        if (is_list_size)
        {
          if (is_dict_size)
            dict_sizes.push_back(int_value);
          else
            list_sizes.push_back({sym.thename.as_string(), int_value});
          continue; // Don't add as regular param - will be combined later
        }
      }
      else if (is_constant_floatbv2t(concrete_value))
      {
        std::string c_float =
          to_constant_floatbv2t(concrete_value).value.to_ansi_c_string();
        value_str = convert_float_to_python(c_float);
      }
      else if (is_constant_bool2t(concrete_value))
        value_str = to_constant_bool2t(concrete_value).value ? "True" : "False";
      else if (is_constant_string2t(concrete_value))
      {
        std::string raw_str =
          to_constant_string2t(concrete_value).value.as_string();
        value_str = "\"" + escape_python_string(raw_str) + "\"";
      }
      else if (is_constant_array2t(concrete_value))
      {
        // Check if this is a character array (string) first
        if (is_char_array(concrete_value))
        {
          // Python string from char array (nondet_str)
          value_str = convert_char_array_to_string(concrete_value);
        }
        else
        {
          // Python list (nondet_list)
          value_str = convert_array_to_python_list(concrete_value);
        }
      }
      else if (is_constant_struct2t(concrete_value))
      {
        // Python dict (nondet_dict)
        value_str = convert_struct_to_python_dict(concrete_value);
      }
      else
        continue; // Skip unsupported types

      // Store list/dict element values for later combination
      if (is_list_elem)
      {
        list_elems.push_back({sym.thename.as_string(), value_str});
        continue; // Don't add as regular param - will be combined later
      }
      if (is_dict_key)
      {
        dict_keys.push_back({sym.thename.as_string(), value_str});
        continue;
      }
      if (is_dict_value)
      {
        dict_values.push_back({sym.thename.as_string(), value_str});
        continue;
      }

      if (is_generic_input_name(var_name))
      {
        const auto named = source_names.find(sym.thename.as_string());
        if (named != source_names.end())
          var_name = named->second;
      }

      // Handle duplicate parameter names by adding numeric suffix
      std::string final_var_name = var_name;
      if (is_generic_input_name(var_name))
      {
        // Generic nondet name - use argN format
        final_var_name = "arg" + std::to_string(current_param_names.size());
      }
      else
      {
        // Check if this name already exists in current_param_names
        int count = 0;
        for (const auto &existing_name : current_param_names)
        {
          if (
            existing_name == final_var_name ||
            existing_name.find(final_var_name) == 0)
            count++;
        }

        if (count > 0)
        {
          // Add numeric suffix to make it unique
          final_var_name = final_var_name + std::to_string(count);
        }
      }

      current_params.push_back(value_str);
      current_param_names.push_back(final_var_name);
    }
  }

  // Determine if we're building a dict (has dict components)
  // If so, skip list building because list_sizes are internal to dict
  // construction
  bool has_dict_components =
    !dict_keys.empty() || !dict_values.empty() || !dict_sizes.empty();

  // Build composite list values from collected size and element values
  // Skip if we have dict components - the sizes are for the dict, not a
  // separate list
  if (!has_dict_components)
  {
    if (list_elems.size() > list_sizes.size())
    {
      // Multi-element list: each loop iteration generated a fresh nondet value
      // Build a single list from all collected element values
      std::string list_str = "[";
      for (size_t j = 0; j < list_elems.size(); ++j)
      {
        if (j > 0)
          list_str += ", ";
        list_str += list_elems[j].second;
      }
      list_str += "]";
      current_params.push_back(list_str);
      current_param_names.push_back("list0");
    }
    else
    {
      // Passed elem_type case: each (size, elem) pair creates [elem] * size
      for (size_t i = 0; i < list_sizes.size() && i < list_elems.size(); ++i)
      {
        BigInt size = list_sizes[i].second;
        const std::string &elem = list_elems[i].second;

        std::string list_str = "[";
        int64_t size_val = size.to_int64();
        if (size_val < 0)
          size_val = 0;
        if (size_val > 100)
          size_val = 100; // Cap at reasonable size

        for (int64_t j = 0; j < size_val; ++j)
        {
          if (j > 0)
            list_str += ", ";
          list_str += elem;
        }
        list_str += "]";

        std::string param_name = "list" + std::to_string(i);
        current_params.push_back(list_str);
        current_param_names.push_back(param_name);
      }

      // Handle orphan list sizes (build list with default element 0)
      for (size_t i = list_elems.size(); i < list_sizes.size(); ++i)
      {
        BigInt size = list_sizes[i].second;
        int64_t size_val = size.to_int64();
        if (size_val < 0)
          size_val = 0;
        if (size_val > 100)
          size_val = 100;

        std::string list_str = "[";
        for (int64_t j = 0; j < size_val; ++j)
        {
          if (j > 0)
            list_str += ", ";
          list_str += "0";
        }
        list_str += "]";

        current_params.push_back(list_str);
        current_param_names.push_back("list" + std::to_string(i));
      }
    }
  }

  // Build composite dict values from collected key and value values
  if (!dict_keys.empty() || !dict_values.empty() || !dict_sizes.empty())
  {
    std::string dict_str = "{";
    size_t num_entries = std::max(dict_keys.size(), dict_values.size());
    for (const BigInt &entries : dict_sizes)
    {
      const int64_t count = entries.to_int64();
      if (count > 0 && static_cast<size_t>(count) > num_entries)
        num_entries =
          std::min(static_cast<size_t>(count), max_generated_dict_entries);
    }

    for (size_t i = 0; i < num_entries; ++i)
    {
      if (i > 0)
        dict_str += ", ";

      std::string key_val;
      if (i < dict_keys.size())
        key_val = dict_keys[i].second;
      else if (dict_key_kind == "str")
        key_val = "\"" + std::to_string(i) + "\"";
      else if (dict_key_kind == "bool")
        key_val = i == 0 ? "False" : "True";
      else
        key_val = std::to_string(i);

      std::string value_val;
      if (i < dict_values.size())
        value_val = dict_values[i].second;
      else if (i < dict_keys.size())
        value_val = dict_keys[i].second;
      else
        value_val = "0";

      dict_str += key_val + ": " + value_val;
    }
    dict_str += "}";

    current_params.push_back(dict_str);
    current_param_names.push_back("dict0");
  }

  // Store collected data if we found any nondet values
  if (!current_params.empty())
  {
    std::lock_guard<std::mutex> lock(data_mutex);

    // Build a map from parameter name to value
    std::map<std::string, std::string> param_map;
    for (size_t i = 0; i < current_param_names.size(); ++i)
      param_map[current_param_names[i]] = current_params[i];

    // Check if we have new parameters not seen before
    std::vector<std::string> new_param_names;
    for (const auto &name : current_param_names)
    {
      if (
        std::find(param_names.begin(), param_names.end(), name) ==
        param_names.end())
      {
        new_param_names.push_back(name);
      }
    }

    // If we found new parameters, update existing test cases with default
    // values
    if (!new_param_names.empty())
    {
      for (const auto &new_name : new_param_names)
      {
        param_names.push_back(new_name);
        // Add default value to all existing test cases
        for (auto &test_case : test_cases)
          test_case.push_back("0");
      }
    }

    // Initialize param names on first collection
    if (param_names.empty())
    {
      param_names = current_param_names;
    }

    // Match parameters by name to handle condition-coverage mode where
    // different branches may collect variables in different orders or subsets
    std::vector<std::string> matched_params;
    matched_params.resize(param_names.size());

    // Match against canonical parameter list
    for (size_t i = 0; i < param_names.size(); ++i)
    {
      auto it = param_map.find(param_names[i]);
      if (it != param_map.end())
      {
        matched_params[i] = it->second;
      }
      else
      {
        // Parameter not found in this counterexample - use default value
        // This can happen in condition-coverage when a parameter isn't used in
        // a branch
        matched_params[i] = "0";
      }
    }

    test_cases.push_back(matched_params);

    // Store function name if we found one
    if (!extracted_func_name.empty() && function_name.empty())
      function_name = extracted_func_name;
  }
}

std::string
pytest_generator::fingerprint(const std::vector<std::string> &test_case)
{
  std::string fp;
  for (const auto &field : test_case)
  {
    fp += std::to_string(field.size());
    fp += ':';
    fp += field;
    fp += ';';
  }
  return fp;
}

void pytest_generator::generate(
  const std::string &output_dir,
  const std::string &file_name) const
{
  std::lock_guard<std::mutex> lock(data_mutex);

  if (test_cases.empty())
  {
    log_warning("No test cases collected. No pytest file generated.");
    return;
  }

  // Deduplicate before writing.
  // Coverage mode collects one counterexample per reached goal,
  // and distinct goals routinely resolve to the same input,
  // so the parametrize list would otherwise repeat identical cases.
  std::vector<std::vector<std::string>> unique_cases;
  unique_cases.reserve(test_cases.size());
  std::unordered_set<std::string> seen;
  for (const auto &tc : test_cases)
  {
    if (seen.insert(fingerprint(tc)).second)
      unique_cases.push_back(tc);
  }

  size_t skipped = test_cases.size() - unique_cases.size();
  if (skipped > 0)
    log_status("Skipped {} duplicate test case(s).", skipped);

  // Extract module name from input file
  std::string input_file = entry_python_file();
  std::string module_name = extract_module_name(input_file);

  const std::filesystem::path out_path =
    std::filesystem::path(output_dir) / file_name;
  if (!begin_pytest_generation(out_path))
    return;

  // Generate pytest file
  std::ofstream pytest_file(out_path);

  // Write file components
  write_file_header(pytest_file, input_file);
  std::string test_func_name =
    function_name.empty() ? "coverage" : function_name;
  write_test_body(
    pytest_file, module_name, test_func_name, param_names, unique_cases);

  pytest_file.close();
  log_status("Wrote generated files to {}", output_dir);
  log_status(
    "Generated pytest test case with {} test(s): {}",
    unique_cases.size(),
    file_name);
}

bool pytest_generator::has_tests() const
{
  std::lock_guard<std::mutex> lock(data_mutex);
  return !test_cases.empty();
}

/// The function holding the assertion that the counterexample violates.
static std::string
violated_function(const symex_target_equationt &target, smt_convt &smt_conv)
{
  for (const auto &step : target.SSA_steps)
    if (
      step.is_assert() && smt_conv.l_get(step.guard).is_true() &&
      smt_conv.l_get(step.cond).is_false())
      return step.source.pc->location.function().as_string();
  return "";
}

void pytest_generator::generate_single(
  const std::string &output_dir,
  const std::string &file_name,
  const symex_target_equationt &target,
  smt_convt &smt_conv,
  const namespacet &ns)
{
  (void)ns; // Suppress unused parameter warning

  // Extract original Python file name and module name
  std::string original_file = entry_python_file();
  std::string module_name = extract_module_name(original_file);

  // Track nondet symbols we've seen to avoid duplicates
  std::unordered_set<std::string> seen_nondets;

  // Current test case parameters (in order)
  std::vector<std::string> current_params;
  std::vector<std::string> current_param_names;

  // Track nondet_list/nondet_dict components for building composite values
  std::vector<std::pair<std::string, BigInt>> list_sizes;
  std::vector<BigInt> dict_sizes;
  std::vector<std::pair<std::string, std::string>> list_elems;
  std::vector<std::pair<std::string, std::string>> dict_keys;
  // See the identically-named local in collect_nondet_values: dict keys are
  // concrete, so the key type has to come from the builder name.
  std::string dict_key_kind;
  std::vector<std::pair<std::string, std::string>> dict_values;

  // Extract function name
  std::string func_name = extract_function_name(target, smt_conv);
  if (func_name.empty())
    func_name = "test_function"; // Fallback

  // Traverse SSA steps to extract nondet variables
  for (auto const &SSA_step : target.SSA_steps)
  {
    // A #decl_nondet init (mark_decl_as_non_det) is not a program input.
    if (
      SSA_step.ignore || !smt_conv.l_get(SSA_step.guard).is_true() ||
      SSA_step.source.pc->location.get_bool("#decl_nondet"))
      continue;

    if (SSA_step.is_assignment())
    {
      // Extract the variable name from lhs first
      std::string var_name;
      if (is_symbol2t(SSA_step.lhs))
      {
        const symbol2t &lhs_sym = to_symbol2t(SSA_step.lhs);
        var_name = clean_variable_name(lhs_sym.get_symbol_name());
      }

      // Track nondet_list/nondet_dict internal variables to build composite
      // values
      bool is_list_size = false;
      bool is_list_elem = false;
      bool is_dict_key = false;
      bool is_dict_value = false;
      bool is_dict_size = false;

      if (SSA_step.source.pc->location.function() != "")
      {
        std::string inner_func_name =
          SSA_step.source.pc->location.function().as_string();

        const nondet_model_scopet scope =
          classify_nondet_model(inner_func_name);
        const bool in_nondet_list = scope.list;
        const bool in_nondet_dict = scope.dict;
        if (!scope.dict_key_kind.empty())
          dict_key_kind = scope.dict_key_kind;

        // Track the role of internal variables. A size helper's only input is
        // the size, which reaches `size` through a temporary since #9923. The
        // builders produce each element from an anonymous `nondet_T()` call, so
        // anything else nondet in scope is an element (a dict's keys are
        // concrete constants, only its values are nondet).
        if (scope.any())
        {
          if (scope.size)
          {
            is_list_size = true;
            is_dict_size = in_nondet_dict;
          }
          else if (in_nondet_list)
            is_list_elem = true;
          else if (in_nondet_dict)
            is_dict_value = true;
        }

        // Skip only loop counters and result variables (not nondet values)
        if (scope.any() && (var_name == "i" || var_name == "result"))
        {
          continue;
        }
      }

      // Also check variable names outside internal functions
      // This handles cases where user passes nondet_int() as argument
      if (!is_list_size && !is_list_elem && !is_dict_key && !is_dict_value)
      {
        if (var_name == "key_type")
          is_dict_key = true;
        else if (var_name == "value_type")
          is_dict_value = true;
        else if (var_name == "elem_type")
          is_list_elem = true;
      }

      // Check if this is a nondet assignment
      auto nondet_expr = symex_slicet::get_nondet_symbol(SSA_step.rhs);
      if (!nondet_expr || !is_symbol2t(nondet_expr))
        continue;

      const symbol2t &sym = to_symbol2t(nondet_expr);
      if (!has_prefix(sym.thename.as_string(), "nondet$"))
        continue;

      // For dict/list components, allow duplicate nondet symbols
      // (key_type and value_type may share the same nondet symbol due to solver
      // optimization)
      bool is_component =
        is_list_size || is_list_elem || is_dict_key || is_dict_value;

      if (seen_nondets.count(sym.thename.as_string()) && !is_component)
        continue;

      if (!seen_nondets.count(sym.thename.as_string()))
        seen_nondets.insert(sym.thename.as_string());

      // Get the concrete value from the solver
      auto concrete_value = smt_conv.get(nondet_expr);

      std::string value_str;
      if (is_constant_int2t(concrete_value))
      {
        BigInt int_value = to_constant_int2t(concrete_value).value;
        value_str = integer2string(int_value);

        // If this is a list/dict size, store it for later use
        if (is_list_size)
        {
          if (is_dict_size)
            dict_sizes.push_back(int_value);
          else
            list_sizes.push_back({sym.thename.as_string(), int_value});
          continue;
        }
      }
      else if (is_constant_floatbv2t(concrete_value))
      {
        std::string c_float =
          to_constant_floatbv2t(concrete_value).value.to_ansi_c_string();
        value_str = convert_float_to_python(c_float);
      }
      else if (is_constant_bool2t(concrete_value))
        value_str = to_constant_bool2t(concrete_value).value ? "True" : "False";
      else if (is_constant_string2t(concrete_value))
      {
        std::string raw_str =
          to_constant_string2t(concrete_value).value.as_string();
        value_str = "\"" + escape_python_string(raw_str) + "\"";
      }
      else if (is_constant_array2t(concrete_value))
      {
        // Check if this is a character array (string) first
        if (is_char_array(concrete_value))
        {
          // Python string from char array (nondet_str)
          value_str = convert_char_array_to_string(concrete_value);
        }
        else
        {
          // Python list (nondet_list)
          value_str = convert_array_to_python_list(concrete_value);
        }
      }
      else if (is_constant_struct2t(concrete_value))
      {
        // Python dict (nondet_dict)
        value_str = convert_struct_to_python_dict(concrete_value);
      }
      else
        value_str = "None"; // Unsupported type

      // Store list/dict element values for later combination
      if (is_list_elem)
      {
        list_elems.push_back({sym.thename.as_string(), value_str});
        continue;
      }
      if (is_dict_key)
      {
        dict_keys.push_back({sym.thename.as_string(), value_str});
        continue;
      }
      if (is_dict_value)
      {
        dict_values.push_back({sym.thename.as_string(), value_str});
        continue;
      }

      // Handle duplicate parameter names by adding numeric suffix
      std::string final_var_name = var_name;
      if (
        var_name.empty() || var_name == "nondet_str" ||
        var_name == "nondet_list" || var_name == "nondet_dict" ||
        var_name == "nondet_int" || var_name == "nondet_float" ||
        var_name == "nondet_bool")
      {
        // Generic nondet name - use argN format
        final_var_name = "arg" + std::to_string(current_param_names.size());
      }
      else
      {
        // Check if this name already exists in current_param_names
        int count = 0;
        for (const auto &existing_name : current_param_names)
        {
          if (
            existing_name == final_var_name ||
            existing_name.find(final_var_name) == 0)
            count++;
        }

        if (count > 0)
        {
          // Add numeric suffix to make it unique
          final_var_name = final_var_name + std::to_string(count);
        }
      }

      current_params.push_back(value_str);
      current_param_names.push_back(final_var_name);
    }
  }

  // Determine if we're building a dict (has dict components)
  // If so, skip list building because list_sizes are internal to dict
  // construction
  bool has_dict_components =
    !dict_keys.empty() || !dict_values.empty() || !dict_sizes.empty();

  // Build composite list values from collected size and element values
  // Skip if we have dict components - the sizes are for the dict, not a
  // separate list
  if (!has_dict_components)
  {
    if (list_elems.size() > list_sizes.size())
    {
      // Multi-element list: each loop iteration generated a fresh nondet value
      // Build a single list from all collected element values
      std::string list_str = "[";
      for (size_t j = 0; j < list_elems.size(); ++j)
      {
        if (j > 0)
          list_str += ", ";
        list_str += list_elems[j].second;
      }
      list_str += "]";
      current_params.push_back(list_str);
      current_param_names.push_back("list0");
    }
    else
    {
      // Passed elem_type case: each (size, elem) pair creates [elem] * size
      for (size_t i = 0; i < list_sizes.size() && i < list_elems.size(); ++i)
      {
        BigInt size = list_sizes[i].second;
        const std::string &elem = list_elems[i].second;

        std::string list_str = "[";
        int64_t size_val = size.to_int64();
        if (size_val < 0)
          size_val = 0;
        if (size_val > 100)
          size_val = 100;

        for (int64_t j = 0; j < size_val; ++j)
        {
          if (j > 0)
            list_str += ", ";
          list_str += elem;
        }
        list_str += "]";

        std::string param_name = "list" + std::to_string(i);
        current_params.push_back(list_str);
        current_param_names.push_back(param_name);
      }

      // Handle orphan list sizes (build list with default element 0)
      for (size_t i = list_elems.size(); i < list_sizes.size(); ++i)
      {
        BigInt size = list_sizes[i].second;
        int64_t size_val = size.to_int64();
        if (size_val < 0)
          size_val = 0;
        if (size_val > 100)
          size_val = 100;

        std::string list_str = "[";
        for (int64_t j = 0; j < size_val; ++j)
        {
          if (j > 0)
            list_str += ", ";
          list_str += "0";
        }
        list_str += "]";

        current_params.push_back(list_str);
        current_param_names.push_back("list" + std::to_string(i));
      }
    }
  }

  // Build composite dict values from collected key and value values
  if (!dict_keys.empty() || !dict_values.empty() || !dict_sizes.empty())
  {
    std::string dict_str = "{";
    size_t num_entries = std::max(dict_keys.size(), dict_values.size());
    for (const BigInt &entries : dict_sizes)
    {
      const int64_t count = entries.to_int64();
      if (count > 0 && static_cast<size_t>(count) > num_entries)
        num_entries =
          std::min(static_cast<size_t>(count), max_generated_dict_entries);
    }

    for (size_t i = 0; i < num_entries; ++i)
    {
      if (i > 0)
        dict_str += ", ";

      std::string key_val;
      if (i < dict_keys.size())
        key_val = dict_keys[i].second;
      else if (dict_key_kind == "str")
        key_val = "\"" + std::to_string(i) + "\"";
      else if (dict_key_kind == "bool")
        key_val = i == 0 ? "False" : "True";
      else
        key_val = std::to_string(i);

      std::string value_val;
      if (i < dict_values.size())
        value_val = dict_values[i].second;
      else if (i < dict_keys.size())
        value_val = dict_keys[i].second;
      else
        value_val = "0";

      dict_str += key_val + ": " + value_val;
    }
    dict_str += "}";

    current_params.push_back(dict_str);
    current_param_names.push_back("dict0");
  }

  // If no nondets found, nothing to generate
  if (current_params.empty())
  {
    log_warning("No nondet variables found. No pytest test case generated.");
    return;
  }

  const std::filesystem::path out_path =
    std::filesystem::path(output_dir) / file_name;
  if (!begin_pytest_generation(out_path))
    return;

  // Generate pytest file
  std::ofstream pytest_file(out_path);

  // Write file components
  write_file_header(pytest_file, original_file);

  std::vector<std::vector<std::string>> test_data = {current_params};
  // A call to func_name cannot fail when the violated assertion lies outside
  // it (#11175). The replay takes the values in the order they were drawn,
  // which the composite inputs, appended last, do not keep.
  const bool replay = !values_only && list_sizes.empty() &&
                      dict_sizes.empty() &&
                      violated_function(target, smt_conv) != func_name;
  if (replay)
    write_replay_test(pytest_file, module_name, current_param_names, test_data);
  else
    write_test_body(
      pytest_file, module_name, func_name, current_param_names, test_data);

  pytest_file.close();
  log_status("Wrote generated files to {}", output_dir);
  log_status("Generated pytest test case: {}", file_name);
}
