// Catch2 header with main
#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <nlohmann/json.hpp>
#include <python-frontend/module/model_reach.h>

using json = nlohmann::json;

namespace
{
json name(const std::string &id)
{
  return {{"_type", "Name"}, {"id", id}};
}

json call(const json &func, json args = json::array())
{
  return {{"_type", "Call"}, {"func", func}, {"args", std::move(args)}};
}

json attribute(const std::string &object, const std::string &attr)
{
  return {{"_type", "Attribute"}, {"value", name(object)}, {"attr", attr}};
}

json expr(const json &value)
{
  return {{"_type", "Expr"}, {"value", value}};
}

json def(const std::string &function, json body = json::array())
{
  if (body.empty())
    body.push_back({{"_type", "Pass"}});
  return {
    {"_type", "FunctionDef"},
    {"name", function},
    {"args", {{"_type", "arguments"}, {"args", json::array()}}},
    {"body", std::move(body)}};
}

json module(json body)
{
  return {{"_type", "Module"}, {"body", std::move(body)}};
}

std::unordered_set<std::string>
reach(const std::vector<json> &program, const std::vector<json> &models)
{
  std::vector<const json *> p;
  std::vector<const json *> m;
  for (const json &j : program)
    p.push_back(&j);
  for (const json &j : models)
    m.push_back(&j);
  return model_reach::reachable_functions(p, m);
}
} // namespace

TEST_CASE("model functions the program can reach", "[model_reach]")
{
  const json numpy = module(
    {def("zeros", {expr(call(name("_fill")))}),
     def("_fill"),
     def("ones"),
     def("dot", {expr(call(attribute("math", "fsum")))})});
  const json math = module({def("fsum"), def("sqrt")});

  SECTION("a call through the module, and what that function calls")
  {
    const auto r =
      reach({module({expr(call(attribute("np", "zeros")))})}, {numpy, math});
    REQUIRE(r == std::unordered_set<std::string>{"zeros", "_fill"});
  }

  SECTION("into another model")
  {
    const auto r =
      reach({module({expr(call(attribute("np", "dot")))})}, {numpy, math});
    REQUIRE(r == std::unordered_set<std::string>{"dot", "fsum"});
  }

  SECTION("a bare name read, called or not")
  {
    const auto r = reach({module({expr(name("sqrt"))})}, {numpy, math});
    REQUIRE(r == std::unordered_set<std::string>{"sqrt"});
  }

  SECTION("a name spelt as a string, as getattr reads it")
  {
    const json text = {{"_type", "Constant"}, {"value", "ones"}};
    const auto r = reach(
      {module({expr(call(name("getattr"), {name("np"), text}))})},
      {numpy, math});
    REQUIRE(r == std::unordered_set<std::string>{"ones"});
  }

  SECTION("from a model's code outside its functions")
  {
    const json eager = module({def("helper"), expr(call(name("sqrt")))});
    const auto r = reach({module(json::array())}, {eager, math});
    REQUIRE(r == std::unordered_set<std::string>{"sqrt"});
  }

  SECTION("from a function of a module that is not a model")
  {
    const json user = module({def("f", {expr(call(attribute("np", "ones")))})});
    const auto r = reach({module(json::array()), user}, {numpy, math});
    REQUIRE(r == std::unordered_set<std::string>{"ones"});
  }

  SECTION("nothing the program does not name")
  {
    REQUIRE(reach({module(json::array())}, {numpy, math}).empty());
  }

  SECTION("a function the converter calls in place of the program's code")
  {
    // `a.T` becomes np.transpose(a), np.random.choice's population np.array.
    const json numpy_model =
      module({def("array"), def("transpose"), def("zeros")});
    const auto r = reach({module(json::array())}, {numpy_model});
    REQUIRE(r == std::unordered_set<std::string>{"array", "transpose"});
  }

  SECTION("an __ESBMC_ helper, which the converter calls by its own name")
  {
    const json helpers =
      module({def("__ESBMC_hypot", {expr(call(name("sqrt")))}), def("other")});
    const auto r = reach({module(json::array())}, {helpers, math});
    REQUIRE(r == std::unordered_set<std::string>{"__ESBMC_hypot", "sqrt"});
  }
}
