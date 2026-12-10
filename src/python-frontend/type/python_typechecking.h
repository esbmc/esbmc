#pragma once

#include <python-frontend/symbol_id.h>

#include <nlohmann/json.hpp>
#include <util/irep/expr.h>
#include <util/irep/std_code.h>
#include <util/irep/std_types.h>
#include <util/irep/type.h>
#include <util/symtab/symbol.h>
#include <util/lang/python_types.h>

#include <string>
#include <unordered_map>
#include <vector>

class python_converter;

class python_typechecking
{
public:
  explicit python_typechecking(python_converter &converter);

  std::vector<typet>
  collect_annotation_types(const nlohmann::json &annotation) const;

  void
  cache_annotation_types(symbolt &symbol, const nlohmann::json &annotation);

  std::vector<typet> get_annotation_types(const std::string &symbol_id) const;

  void inject_parameter_type_assertions(
    const nlohmann::json &function_node,
    const symbol_id &function_id,
    const code_typet &type,
    exprt &function_body);

  exprt build_isinstance_check(
    const exprt &value_expr,
    const typet &annotated_type) const;

  bool build_type_assertion(
    const exprt &value_expr,
    const typet &annotated_type,
    const std::vector<typet> &allowed_types,
    const std::string &context_name,
    const locationt &location,
    code_assertt &out_assert) const;

  void emit_type_annotation_assertion(
    const exprt &value_expr,
    const typet &annotated_type,
    const std::vector<typet> &allowed_types,
    const std::string &context_name,
    const locationt &location,
    codet &target_block);

  std::string get_constructor_name(const nlohmann::json &func_node) const;

  bool class_derives_from(
    const std::string &class_name,
    const std::string &expected_base) const;

private:
  exprt build_none_check(const exprt &value_expr) const;
  /// The Optional struct @p value_expr is, or points to, or nil.
  exprt optional_struct(const exprt &value_expr) const;

  python_converter &converter_;
  std::unordered_map<std::string, std::vector<typet>> annotation_type_cache_;
};
