#include <python-frontend/python_converter.h>
#include <python-frontend/model_path.h>
#include <python-frontend/module/model_reach.h>
#include <python-frontend/symbol_id.h>
#include <util/config/config.h>

#include <stdexcept>

// Whether the def being converted is one this run may leave out: a function
// of an imported model, outside any class or function. A further file on the
// command line brings its imports into the module pool after the first model
// is converted, so such runs convert them all.
bool python_converter::may_skip_model_function() const
{
  return is_importing_module && model_path::in_models(current_python_file) &&
         current_class_name_.empty() && function_body_depth_ == 0 &&
         !(extra_asts_ && !extra_asts_->empty()) &&
         !config.options.get_bool_option("python-all-model-functions");
}

// The model functions the program may reach, and the names of the functions
// directly in a model's body, computed once the module pool is complete.
// ast_json is the module being converted; the program starts at the entry
// module.
void python_converter::compute_reachable_model_functions()
{
  std::vector<const nlohmann::json *> program{entry_ast_};
  std::vector<const nlohmann::json *> models;
  for (const auto &[name, module] : module_ast_pool_)
    (model_path::in_models(module.value("filename", "")) ? models : program)
      .push_back(&module);
  reachable_model_functions_ =
    model_reach::reachable_functions(program, models);
  for (const nlohmann::json *model : models)
    for (const nlohmann::json &statement : (*model)["body"])
      if (statement.value("_type", "") == "FunctionDef")
        model_function_names_.insert(statement.value("name", ""));
}

// An imported model is converted whole, and most of its functions serve
// programs other than this one: numpy.py and math.py alone hold over 150,
// whose conversion is most of what importing numpy costs. Those the program
// cannot reach are left out; their JSON stays in the module, so annotation and
// any lookup into the AST are unchanged. Only a def directly in a model's
// body, which reachable_functions saw, is left out.
bool python_converter::skips_unreachable_model_function(
  const nlohmann::json &function_node)
{
  if (!may_skip_model_function())
    return false;
  if (!reachable_model_functions_)
    compute_reachable_model_functions();
  const std::string name = function_node.value("name", "");
  if (
    reachable_model_functions_->contains(name) ||
    !model_function_names_.contains(name))
    return false;
  skipped_model_functions_.insert(
    symbol_id(current_python_file, "", name).to_string());
  return true;
}

void python_converter::refuse_unconverted_model_function(
  const std::string &id) const
{
  if (skipped_model_functions_.contains(id))
    throw std::runtime_error(
      "internal error: the model function " + id +
      " was left unconverted as unreachable, yet the program calls it; "
      "--python-all-model-functions converts it");
}

namespace
{
// The first symbol `node` refers to among `ids`, or nullptr.
const std::string *
refers_to(const irept &node, const std::unordered_set<std::string> &ids)
{
  if (node.id() == "symbol")
  {
    const auto found = ids.find(node.get_string("identifier"));
    if (found != ids.end())
      return &*found;
  }
  for (const irept &child : node.get_sub())
    if (const std::string *id = refers_to(child, ids))
      return id;
  for (const auto &[name, child] : node.get_named_sub())
    if (const std::string *id = refers_to(child, ids))
      return id;
  return nullptr;
}
} // namespace

void python_converter::refuse_skipped_model_function_references() const
{
  if (skipped_model_functions_.empty())
    return;
  const std::string *found = nullptr;
  symbol_table_.foreach_operand([&](const symbolt &symbol) {
    if (!found)
      found = refers_to(symbol.get_value(), skipped_model_functions_);
  });
  if (found)
    throw std::runtime_error(
      "internal error: the model function " + *found +
      " was left unconverted as unreachable, yet the program refers to it; "
      "--python-all-model-functions converts it");
}
