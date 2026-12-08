#pragma once

#include <nlohmann/json.hpp>
#include <string>

/// The class of every element of the list attribute @p attr, when the module
/// sets it once, to a list of one class's constructions, and otherwise only
/// reads its items by subscript (#10354). Every object holding @p attr then
/// holds that list. Returns "" otherwise.
std::string
attribute_element_class(const nlohmann::json &ast, const std::string &attr);
