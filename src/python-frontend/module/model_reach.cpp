#include <python-frontend/module/model_reach.h>

#include <cctype>
#include <unordered_map>

namespace
{
using json = nlohmann::json;

bool is_identifier(const std::string &text)
{
  if (text.empty() || std::isdigit(static_cast<unsigned char>(text[0])))
    return false;
  for (char c : text)
    if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_')
      return false;
  return true;
}

// Every name `node` mentions: a Name's id, an Attribute's attr, an imported
// alias and any string constant that is an identifier.
void names_in(const json &node, std::vector<std::string> &out)
{
  if (node.is_array())
  {
    for (const json &child : node)
      names_in(child, out);
    return;
  }
  if (!node.is_object())
    return;
  const std::string type = node.value("_type", "");
  if (type == "Name")
    out.push_back(node.value("id", ""));
  else if (type == "Attribute")
    out.push_back(node.value("attr", ""));
  else if (type == "alias")
    out.push_back(node.value("name", ""));
  else if (
    type == "Constant" && node.contains("value") && node["value"].is_string() &&
    is_identifier(node["value"]))
    out.push_back(node["value"]);
  for (const auto &[key, child] : node.items())
    if (child.is_structured())
      names_in(child, out);
}

// The model functions the converter calls in place of the program's own code,
// which therefore need not name them: `a.T` becomes np.transpose(a)
// (converter_stmt.cpp) and np.random.choice copies its population with
// np.array (numpy_random.cpp).
const std::vector<std::string> converter_calls = {"array", "transpose"};

bool is_function(const json &statement)
{
  const std::string type = statement.value("_type", "");
  return type == "FunctionDef" || type == "AsyncFunctionDef";
}
} // namespace

namespace model_reach
{
std::unordered_set<std::string> reachable_functions(
  const std::vector<const json *> &program,
  const std::vector<const json *> &models)
{
  std::vector<std::string> pending = converter_calls;
  for (const json *module : program)
    names_in(*module, pending);

  std::unordered_map<std::string, std::vector<const json *>> functions;
  static const json no_body = json::array();
  for (const json *model : models)
    for (const json &statement :
         model->contains("body") ? (*model)["body"] : no_body)
    {
      if (!is_function(statement))
      {
        names_in(statement, pending);
        continue;
      }
      const std::string name = statement.value("name", "");
      functions[name].push_back(&statement);
      if (name.rfind("__ESBMC_", 0) == 0)
        pending.push_back(name);
    }

  std::unordered_set<std::string> reached;
  while (!pending.empty())
  {
    const std::string name = std::move(pending.back());
    pending.pop_back();
    const auto found = functions.find(name);
    if (found == functions.end() || !reached.insert(name).second)
      continue;
    for (const json *function : found->second)
      names_in(*function, pending);
  }
  return reached;
}
} // namespace model_reach
