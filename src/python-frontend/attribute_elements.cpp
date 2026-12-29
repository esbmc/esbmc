#include <python-frontend/attribute_elements.h>
#include <python-frontend/json_utils.h>

namespace
{
/// How a module sets and reads one attribute name, for
/// attribute_element_class.
struct attribute_uses
{
  std::vector<const nlohmann::json *> values;
  int stores = 0;
  bool other_use = false;
};
} // namespace

static void scan_attribute_uses(
  const nlohmann::json &node,
  const nlohmann::json *parent,
  const std::string &key,
  const std::string &attr,
  attribute_uses &uses)
{
  if (node.is_array())
  {
    for (const auto &child : node)
      scan_attribute_uses(child, parent, key, attr, uses);
    return;
  }
  if (!node.is_object())
    return;
  const std::string kind = node.value("_type", "");
  if (kind == "Name")
  {
    const std::string id = node.value("id", "");
    uses.other_use |= id == "setattr" || id == "vars";
  }
  if (kind == "Attribute" && node.value("attr", "") == "__dict__")
    uses.other_use = true;
  const auto sets_attr = [&attr](const nlohmann::json &target) {
    return target.value("_type", "") == "Attribute" &&
           target.value("attr", "") == attr;
  };
  if (
    (kind == "Assign" && node["targets"].size() == 1 &&
     sets_attr(node["targets"][0])) ||
    (kind == "AnnAssign" && sets_attr(node["target"]) &&
     !node["value"].is_null()))
    uses.values.push_back(&node["value"]);
  if (kind == "Attribute" && node.value("attr", "") == attr)
  {
    const std::string ctx = node["ctx"].value("_type", "");
    const std::string parent_kind = parent ? parent->value("_type", "") : "";
    if (
      ctx == "Store" && ((parent_kind == "Assign" && key == "targets") ||
                         (parent_kind == "AnnAssign" && key == "target")))
      ++uses.stores;
    else if (
      ctx != "Load" || parent_kind != "Subscript" || key != "value" ||
      (*parent)["ctx"].value("_type", "") != "Load")
      uses.other_use = true;
  }
  for (const auto &[child_key, child] : node.items())
    scan_attribute_uses(child, &node, child_key, attr, uses);
}

/// The class a list display or comprehension constructs every element of, or
/// "" when its elements are not all one class's constructions.
static std::string constructed_element_class(const nlohmann::json &value)
{
  const auto constructed = [](const nlohmann::json &elt) -> std::string {
    return elt.value("_type", "") == "Call" &&
               elt["func"].value("_type", "") == "Name"
             ? elt["func"].value("id", "")
             : "";
  };
  const std::string kind = value.value("_type", "");
  if (kind == "ListComp")
    return constructed(value["elt"]);
  if (kind != "List" || value["elts"].empty())
    return "";
  const std::string cls = constructed(value["elts"][0]);
  for (const auto &elt : value["elts"])
    if (constructed(elt) != cls)
      return "";
  return cls;
}

std::string
attribute_element_class(const nlohmann::json &ast, const std::string &attr)
{
  attribute_uses uses;
  scan_attribute_uses(ast["body"], nullptr, "", attr, uses);
  if (uses.other_use || uses.values.size() != 1 || uses.stores != 1)
    return "";
  const std::string cls = constructed_element_class(*uses.values.front());
  if (cls.empty() || !json_utils::is_class(cls, ast))
    return "";
  for (const auto &member : json_utils::find_class(ast["body"], cls)["body"])
    if (member.value("name", "") == "__new__")
      return "";
  return cls;
}
