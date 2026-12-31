// The entries value_set_analysist derives from the types of the globals. The
// symbols carry legacy types, as the frontends set them, so that the lazy
// migration to IREP2 is part of what is tested.

#define CATCH_CONFIG_RUNNER
#include <catch2/catch.hpp>

#include <pointer-analysis/value_set_analysis.h>
#include <util/arith/arith_tools.h>
#include <util/config/config.h>
#include <util/irep/std_types.h>
#include <util/lang/c_types.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

#include <set>

int main(int argc, char *argv[])
{
  config.ansi_c.set_data_model(configt::LP64);
  return Catch::Session().run(argc, argv);
}

namespace
{
using entry_sett = std::set<std::pair<std::string, std::string>>;

struct_union_typet::componentt member(const char *name, const typet &type)
{
  return struct_union_typet::componentt(name, type);
}

void add_global(contextt &ctx, const char *id, const typet &type)
{
  symbolt sym;
  sym.id = id;
  sym.name = id;
  sym.mode = "C";
  sym.lvalue = true;
  sym.static_lifetime = true;
  sym.set_type(type);
  REQUIRE_FALSE(ctx.add(sym));
}

entry_sett globals_of(const contextt &ctx, bool integers)
{
  const namespacet ns(ctx);
  std::list<value_sett::entryt> entries;
  value_set_analysist(ns, integers).get_globals(entries);

  entry_sett result;
  for (const value_sett::entryt &e : entries)
    result.emplace(e.identifier, e.suffix);
  CHECK(result.size() == entries.size());
  return result;
}
} // namespace

TEST_CASE("Entries name each pointer inside a global", "[value_set_analysis]")
{
  const typet ptr = pointer_typet(int_type());

  union_typet u;
  u.set("tag", "u");
  u.components().push_back(member("up", ptr));
  u.components().push_back(member("uc", char_type()));

  struct_typet node;
  node.set("tag", "node");
  node.components().push_back(
    member("next", pointer_typet(symbol_typet("tag-node"))));
  node.components().push_back(member("n", int_type()));
  node.components().push_back(member("u", u));
  node.components().push_back(
    member("ps", array_typet(ptr, from_integer(3, size_type()))));

  contextt ctx;
  symbolt tag;
  tag.id = "tag-node";
  tag.name = "tag-node";
  tag.mode = "C";
  tag.is_type = true;
  tag.set_type(node);
  REQUIRE_FALSE(ctx.add(tag));

  add_global(ctx, "p", ptr);
  add_global(ctx, "i", int_type());
  add_global(
    ctx,
    "nodes",
    array_typet(symbol_typet("tag-node"), from_integer(2, size_type())));

  const entry_sett expected{
    {"p", ""},
    {"nodes", "[].next"},
    {"nodes", "[].u.up"},
    {"nodes", "[].ps[]"}};
  CHECK(globals_of(ctx, false) == expected);
  CHECK(globals_of(ctx, true) == expected);
}

TEST_CASE("Entries name integers of pointer width", "[value_set_analysis]")
{
  struct_typet s;
  s.set("tag", "s");
  s.components().push_back(member("address", unsignedbv_typet(64)));
  s.components().push_back(member("small", unsignedbv_typet(32)));

  contextt ctx;
  add_global(ctx, "signed", signedbv_typet(64));
  add_global(ctx, "wide", signedbv_typet(128));
  add_global(ctx, "real", double_type());
  add_global(ctx, "s", s);

  CHECK(globals_of(ctx, false).empty());
  CHECK(globals_of(ctx, true) == entry_sett{{"signed", ""}, {"s", ".address"}});
}

TEST_CASE("Entries skip a global of incomplete type", "[value_set_analysis]")
{
  contextt ctx;
  add_global(ctx, "opaque", typet("incomplete_struct"));

  CHECK(globals_of(ctx, false).empty());
  CHECK(globals_of(ctx, true).empty());
}

// The CBMC reader leaves a c_enum, which has the width of int (C99 6.7.2.2p4)
// and so can hold an address where int is as wide as a pointer.
TEST_CASE("Entries treat an enum as an integer", "[value_set_analysis]")
{
  contextt ctx;
  add_global(ctx, "e", typet("c_enum"));

  CHECK(globals_of(ctx, true).empty());

  config.ansi_c.set_data_model(configt::ILP32);
  const entry_sett narrow = globals_of(ctx, false);
  const entry_sett with_integers = globals_of(ctx, true);
  config.ansi_c.set_data_model(configt::LP64);

  CHECK(narrow.empty());
  CHECK(with_integers == entry_sett{{"e", ""}});
}
