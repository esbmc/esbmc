#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <python-frontend/python_converter.h>
#include <python-frontend/module/global_scope.h>
#include <python-frontend/type/type_handler.h>
#include <util/config/config.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>

TEST_CASE("complex type helpers", "[python-frontend][complex]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  SECTION("detects complex struct type")
  {
    const struct_typet complex_type = get_complex_struct_type();

    REQUIRE(is_complex_type(complex_type));
    REQUIRE(complex_type.tag().as_string() == "complex");
    REQUIRE(complex_type.components().size() == 2);
    REQUIRE(complex_type.components()[0].get_name() == "real");
    REQUIRE(complex_type.components()[1].get_name() == "imag");
    REQUIRE(complex_type.components()[0].type() == double_type());
    REQUIRE(complex_type.components()[1].type() == double_type());
  }

  SECTION("builds complex expression with double components")
  {
    const exprt real = from_integer(3, signedbv_typet(32));
    const exprt imag = from_double(4.5, double_type());

    const exprt complex_expr = make_complex(real, imag);

    REQUIRE(complex_expr.id() == "struct");
    REQUIRE(is_complex_type(complex_expr.type()));
    REQUIRE(complex_expr.operands().size() == 2);
    REQUIRE(complex_expr.operands()[0].type() == double_type());
    REQUIRE(complex_expr.operands()[1].type() == double_type());
  }

  SECTION("promotes scalar and keeps complex unchanged")
  {
    const exprt scalar = from_integer(7, signedbv_typet(32));
    const exprt promoted = promote_to_complex(scalar);

    REQUIRE(is_complex_type(promoted.type()));
    REQUIRE(promoted.operands().size() == 2);
    REQUIRE(promoted.operands()[0].type() == double_type());
    REQUIRE(promoted.operands()[1].type() == double_type());

    // A bool converts to double through an int.
    const exprt flag = true_exprt();
    REQUIRE(
      promote_to_complex(flag) ==
      promote_to_complex(typecast_exprt(flag, long_long_int_type())));
    REQUIRE(
      promote_to_complex(flag) !=
      make_complex(flag, from_double(0.0, double_type())));

    const exprt already_complex = make_complex(
      from_double(1.0, double_type()), from_double(2.0, double_type()));
    const exprt unchanged = promote_to_complex(already_complex);

    REQUIRE(unchanged == already_complex);
  }

  SECTION("recognizes symbol type representation")
  {
    const typet complex_symbol_type = symbol_typet("tag-complex");
    REQUIRE(is_complex_type(complex_symbol_type));
  }

  SECTION("registers complex type in symbol table through get_typet")
  {
    contextt context;
    global_scope global_scope;
    const nlohmann::json ast = {
      {"_type", "Module"},
      {"body", nlohmann::json::array()},
      {"filename", "test.py"},
      {"type_ignores", nlohmann::json::array()}};

    python_converter converter(context, &ast, global_scope);
    const typet complex_type =
      converter.get_type_handler().get_typet(std::string("complex"));

    REQUIRE(is_complex_type(complex_type));

    const symbolt *complex_type_symbol = context.find_symbol("tag-complex");
    REQUIRE(complex_type_symbol != nullptr);
    REQUIRE(complex_type_symbol->is_type);
    REQUIRE(complex_type_symbol->id.as_string() == "tag-complex");
    REQUIRE(is_complex_type(complex_type_symbol->get_type()));

    // Generic paths build named type lookups as "tag-" + struct_tag.
    // Keep struct tag as "complex" so this resolves to "tag-complex".
    const struct_typet &stored_struct =
      to_struct_type(complex_type_symbol->get_type());
    const std::string derived_lookup = "tag-" + stored_struct.tag().as_string();
    REQUIRE(derived_lookup == "tag-complex");
  }
}

TEST_CASE(
  "the IREP2 complex type is the legacy struct of two doubles",
  "[python-frontend][irep2][complex]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  struct_typet expected;
  expected.tag("complex");
  for (const char *name : {"real", "imag"})
    expected.components().emplace_back(name, name, double_type());

  REQUIRE(get_complex_struct_type2() == migrate_type(expected));
  REQUIRE(full_eq(get_complex_struct_type(), expected));
}

TEST_CASE(
  "the complex tests compare the whole struct name",
  "[python-frontend][irep2][complex]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.components().push_back(
      struct_typet::componentt("real", "real", double_type()));
    t.tag(tag);
    return t;
  };

  const auto require = [](const typet &t, bool is_complex, bool is_complex64) {
    INFO(t.pretty());
    REQUIRE(is_complex_type(t) == is_complex);
    REQUIRE(is_complex_struct(migrate_type(t)) == is_complex);
    REQUIRE(is_complex64_type(t) == is_complex64);
    REQUIRE(is_complex64_struct(migrate_type(t)) == is_complex64);
  };

  require(get_complex_struct_type(), true, false);
  require(tagged("tag-complex"), true, false);
  require(symbol_typet("tag-complex"), true, false);
  require(get_complex64_struct_type(), true, true);

  complex_typet c_complex;
  c_complex.set_base_type(double_type());
  union_typet union_type;
  union_type.tag("complex");

  for (const typet &t : std::vector<typet>{
         tagged("complex64_pair"),
         tagged("Complex"),
         tagged("tag-complex64"),
         struct_typet(),
         symbol_typet("tag-complex64"),
         symbol_typet("complex"),
         pointer_typet(get_complex_struct_type()),
         array_typet(get_complex64_struct_type(), from_integer(2, size_type())),
         c_complex,
         union_type,
         double_type(),
         typet(),
         static_cast<const typet &>(get_nil_irep())})
    require(t, false, false);

  // migrate_type crashes on an array without a size.
  const array_typet unsized(get_complex_struct_type(), nil_exprt());
  struct_typet holds_unsized = tagged("Holder");
  holds_unsized.components().emplace_back("a", "a", unsized);
  for (const typet &t : std::vector<typet>{unsized, holds_unsized})
  {
    REQUIRE_FALSE(is_complex_type(t));
    REQUIRE_FALSE(is_complex64_type(t));
  }
}

TEST_CASE(
  "a complex64 component is read as a double and stored as a float",
  "[python-frontend][irep2][complex]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  const namespacet ns(context);
  struct migrate_lookupt
  {
    explicit migrate_lookupt(const namespacet &ns)
    {
      migrate_namespace_lookup = &ns;
    }
    ~migrate_lookupt()
    {
      migrate_namespace_lookup = nullptr;
    }
  } const lookup(ns);

  const symbol_exprt narrow("z", get_complex64_struct_type());
  const symbol_exprt wide("w", get_complex_struct_type());

  expr2tc narrow2, wide2;
  migrate_expr(narrow, narrow2);
  migrate_expr(wide, wide2);
  const expr2tc narrow_part = complex_part(narrow2, "real");
  REQUIRE(is_typecast2t(narrow_part));
  REQUIRE(to_typecast2t(narrow_part).from->type == migrate_type(float_type()));
  REQUIRE(is_member2t(complex_part(wide2, "real")));
  REQUIRE(complex_member(narrow, "imag", double_type()).id() == "typecast");
  REQUIRE(complex_member(wide, "imag", double_type()).id() == "member");

  // The IREP2 part is what each legacy form migrates to.
  for (const symbol_exprt &value : {narrow, wide})
    for (const char *name : {"real", "imag"})
    {
      const expr2tc part = complex_part(migrate_expr(value), name);
      REQUIRE(part == migrate_expr(complex_part(value, name)));
      REQUIRE(part == migrate_expr(complex_member(value, name, double_type())));
    }

  const exprt one = from_double(1.0, double_type());
  for (const struct_typet &type :
       {get_complex64_struct_type(), get_complex_struct_type()})
  {
    const exprt stored = complex_as_element(one, one, type);
    REQUIRE(is_complex64_type(stored.type()) == is_complex64_type(type));
    for (std::size_t i = 0; i < 2; ++i)
      REQUIRE(stored.operands()[i].type() == type.components()[i].type());
  }
}
