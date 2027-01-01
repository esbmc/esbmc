#include <python-frontend/model_path.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/symbol_id.h>
#include <util/config/config.h>
#include <util/irep/std_code.h>

#include <boost/filesystem.hpp>

namespace fs = boost::filesystem;

codet python_converter::convert_expression_to_code(exprt &expr)
{
  if (expr.is_code())
    return static_cast<codet &>(expr);

  codet code("expression");
  code.location() = expr.location();
  code.move_to_operands(expr);
  return code;
}

symbolt python_converter::create_symbol(
  const std::string &module,
  const std::string &name,
  const std::string &id,
  const locationt &location,
  const typet &type) const
{
  symbolt symbol;
  symbol.mode = "Python";
  symbol.module = module;
  symbol.location = location;
  // Legacy where the seam loses data: a class struct its methods and its
  // components' access, and a `bytes` array its #cpp_type tag, which
  // migrate_type_back does not restore on arrays.
  if (type.is_code() || (type.is_pointer() && type.subtype().is_code()))
    python_expr::set_function_type(symbol, type);
  else if (
    type.is_struct() || type.is_union() || type_utils::is_bytes_array(type))
    symbol.set_type(type);
  else
    python_expr::set_symbol_type_if_carried(symbol, type);
  symbol.name = name;
  symbol.id = id;
  return symbol;
}

void python_converter::ensure_void_void_intrinsic(
  const std::string &name,
  const locationt &location)
{
  const std::string symbol_id = "c:@F@" + name;
  if (symbol_table_.find_symbol(symbol_id) != nullptr)
    return;
  code_typet fn_type;
  fn_type.return_type() = empty_typet();
  symbolt symbol =
    create_symbol(python_file(), name, symbol_id, location, fn_type);
  add_symbol(symbol);
}

symbol_id python_converter::create_symbol_id(const std::string &filename) const
{
  return symbol_id(filename, current_class_name_, current_func_name_);
}

symbol_id python_converter::create_symbol_id() const
{
  return symbol_id(
    current_python_file, current_class_name_, current_func_name_);
}

locationt
python_converter::get_location_from_decl(const nlohmann::json &ast_node) const
{
  locationt location;
  if (ast_node.contains("lineno"))
    location.set_line(ast_node["lineno"].get<int>());

  if (ast_node.contains("col_offset"))
    location.set_column(ast_node["col_offset"].get<int>());

  location.set_file(current_python_file.c_str());
  location.set_function(current_func_name_);
  return location;
}

void python_converter::copy_location_fields_from_decl(
  const nlohmann::json &from,
  nlohmann::json &to) const
{
  const locationt loc = get_location_from_decl(from);
  const std::string line = id2string(loc.get_line());
  if (!line.empty())
    to["lineno"] = std::stoi(line);

  const std::string column = id2string(loc.get_column());
  if (!column.empty())
    to["col_offset"] = std::stoi(column);

  if (from.contains("end_lineno"))
    to["end_lineno"] = from["end_lineno"];
  if (from.contains("end_col_offset"))
    to["end_col_offset"] = from["end_col_offset"];
}

bool python_converter::type_assertions_enabled() const
{
  return config.options.get_bool_option("is-instance-check");
}

bool python_converter::is_coverage_mode() const
{
  return config.options.get_bool_option("condition-coverage") ||
         config.options.get_bool_option("condition-coverage-claims") ||
         config.options.get_bool_option("condition-coverage-rm") ||
         config.options.get_bool_option("condition-coverage-claims-rm") ||
         config.options.get_bool_option("branch-coverage") ||
         config.options.get_bool_option("branch-coverage-claims") ||
         config.options.get_bool_option("branch-function-coverage") ||
         config.options.get_bool_option("branch-function-coverage-claims");
}

/// Every mode that must see the original assert and its call. Beyond the
/// coverage modes, --dead-code-check keeps a verdict and so is deliberately
/// not part of is_coverage_mode() (#6387), but folding the assert would drop
/// the call and report everything reachable only through it as CWE-561
/// (#7268).
bool python_converter::is_assert_fold_disabled() const
{
  return is_coverage_mode() ||
         config.options.get_bool_option("assertion-coverage") ||
         config.options.get_bool_option("assertion-coverage-claims") ||
         config.options.get_bool_option("dead-code-check");
}

bool python_converter::is_pytest_generation_mode() const
{
  return config.options.get_bool_option("generate-pytest-testcase");
}

bool python_converter::is_program_file(const std::string &file) const
{
  // The file(s) under verification are never a model — not even when passed
  // by a bare relative name (e.g. `main.py`) that the no-directory heuristic
  // in is_model_file() would otherwise misread as a model. That
  // misclassification disabled `and`/`or` short-circuit lowering for the main
  // module, so a guard like `x is None or x.field is None` was emitted as an
  // eager compound operand and the verdict flipped depending on whether the
  // source was given by relative or absolute path (QuixBugs detect_cycle).
  if (file == main_python_file)
    return true;

  // Extra positional Python files passed on the command line (github #6211)
  // are translation units of the same program, not imported/model files, and
  // must be exempted from the model heuristic the same way main_python_file
  // is.
  if (extra_asts_)
  {
    for (const auto &extra_ast : *extra_asts_)
    {
      if (
        extra_ast.contains("filename") &&
        extra_ast["filename"].get<std::string>() == file)
        return true;
    }
  }

  return false;
}

bool python_converter::is_model_file(const nlohmann::json &node) const
{
  const std::string location = get_location_from_decl(node).file().as_string();
  if (is_program_file(location))
    return false;

  const std::string file = model_path::normalised(location);
  if (model_path::in_models(file))
    return true;

  if (file.find('/') == std::string::npos)
  {
    if (file.size() >= 3 && file.compare(file.size() - 3, 3, ".py") == 0)
      return true;
    return false;
  }

  const std::string suffix = "/models/" + file;
  for (const auto &entry : imported_modules)
  {
    const std::string path = model_path::normalised(entry.second);
    if (
      path.size() >= suffix.size() &&
      path.compare(path.size() - suffix.size(), suffix.size(), suffix) == 0)
      return true;
  }

  return false;
}

void python_converter::append_models_from_directory(
  std::list<std::string> &file_list,
  const std::string &dir_path)
{
  fs::path directory(dir_path);

  // Checks if the directory exists
  if (!fs::exists(directory) || !fs::is_directory(directory))
    return;

  // Iterates over the files in the directory
  for (fs::directory_iterator it(directory), end_it; it != end_it; ++it)
  {
    if (fs::is_regular_file(*it) && it->path().extension() == ".json")
    {
      std::string file_name =
        directory.filename().string() + "/" +
        it->path().stem().string(); // File name without the extension
      file_list.push_back(file_name);

      imported_modules[it->path().stem().string()] = it->path().string();
    }
  }
}

/// Whether \p node calls chr() with a code point that may not be ASCII.
static bool may_build_non_ascii_char(const nlohmann::json &node)
{
  if (
    node.value("_type", "") != "Call" || node["args"].size() != 1 ||
    node["func"].value("id", "") != "chr")
    return false;
  const nlohmann::json value = node["args"][0].value("value", nlohmann::json());
  return !value.is_number_integer() || value.get<long long>() >= 0x80;
}

static bool holds_non_ascii_str(const nlohmann::json &node)
{
  if (!node.is_structured())
    return false;
  // A str expression statement, such as a docstring, is never indexed.
  if (
    node.is_object() && node.value("_type", "") == "Expr" &&
    node.contains("value") && node["value"].value("_type", "") == "Constant" &&
    node["value"].contains("value") && node["value"]["value"].is_string())
    return false;
  if (
    node.is_object() && node.value("_type", "") == "Constant" &&
    node.contains("value") && node["value"].is_string())
  {
    const std::string &text = node["value"].get_ref<const std::string &>();
    return std::any_of(text.begin(), text.end(), [](char c) {
      return static_cast<unsigned char>(c) >= 0x80;
    });
  }
  if (node.is_object() && may_build_non_ascii_char(node))
    return true;
  return std::any_of(node.begin(), node.end(), holds_non_ascii_str);
}

bool python_converter::has_non_ascii_str_literal() const
{
  if (!non_ascii_str_literal_)
    non_ascii_str_literal_ =
      holds_non_ascii_str(*entry_ast_) ||
      (extra_asts_ != nullptr &&
       std::any_of(
         extra_asts_->begin(), extra_asts_->end(), holds_non_ascii_str));
  return *non_ascii_str_literal_;
}

// Whether `text`, read as a printf-style format, has a `%c` conversion, which
// may carry a key, flags, a width and a precision: `%(k)-1.1c`.
static bool has_char_conversion(const std::string &text)
{
  size_t at = text.find('%');
  while (at != std::string::npos)
  {
    const size_t spec =
      text.compare(at, 2, "%(") == 0 ? text.find(')', at) : at + 1;
    const size_t conversion = text.find_first_not_of(")-+ .0123456789", spec);
    if (conversion == std::string::npos)
      return false;
    if (text[conversion] == 'c')
      return true;
    at = text.find('%', conversion + 1);
  }
  return false;
}

// Whether the module `node` spells a NUL, or names a way to build one: chr(0),
// bytes.decode() and `%c`.
static bool may_build_nul(const nlohmann::json &node)
{
  if (node.is_string())
  {
    const std::string &text = node.get_ref<const std::string &>();
    return text == "chr" || text == "decode" || has_char_conversion(text) ||
           text.find('\0') != std::string::npos;
  }
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), may_build_nul);
}

bool python_converter::any_program_ast(
  bool (*holds)(const nlohmann::json &)) const
{
  return holds(*entry_ast_) ||
         std::any_of(
           module_ast_pool_.begin(),
           module_ast_pool_.end(),
           [&](const auto &module) {
             return !model_path::in_models(
                      module.second.value("filename", "")) &&
                    holds(module.second);
           }) ||
         (extra_asts_ != nullptr &&
          std::any_of(extra_asts_->begin(), extra_asts_->end(), holds));
}

bool python_converter::may_hold_nul_str() const
{
  if (!nul_str_)
    nul_str_ = any_program_ast(may_build_nul);
  return *nul_str_;
}

/// Whether code under \p node may tell two equal strings apart by identity.
static bool may_observe_identity(const nlohmann::json &node)
{
  const auto is_constant = [](const nlohmann::json &operand) {
    return operand.value("_type", "") == "Constant";
  };
  const std::string type = node.is_object() ? node.value("_type", "") : "";
  if (type == "Name" && node["id"] == "id")
    return true;
  if (type == "Compare" && !is_constant(node["left"]))
    for (size_t i = 0; i < node["ops"].size(); ++i)
      if (
        node["ops"][i]["_type"].get<std::string>().starts_with("Is") &&
        !is_constant(node["comparators"][i]))
        return true;
  return node.is_structured() &&
         std::any_of(node.begin(), node.end(), may_observe_identity);
}

bool python_converter::program_observes_identity() const
{
  if (!observes_identity_)
    observes_identity_ = any_program_ast(may_observe_identity);
  return *observes_identity_;
}
