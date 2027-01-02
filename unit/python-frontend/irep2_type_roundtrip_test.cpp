#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <python-frontend/type/type_handler.h>
#include <python-frontend/type/type_utils.h>
#include <python-frontend/python-dict/python_dict_handler.h>
#include <python-frontend/python-list/list_type_inference.h>
#include <python-frontend/python-list/python_list.h>
#include <python-frontend/python_converter.h>
#include <python-frontend/python_expr_builder.h>
#include <python-frontend/tuple/tuple_handler.h>
#include <python-frontend/module/global_scope.h>
#include <irep2/irep2_utils.h>
#include <util/config/config.h>
#include <util/symtab/context.h>
#include <util/symtab/namespace.h>
#include <util/irep/migrate.h>
#include <util/lang/c_types.h>
#include <util/lang/python_types.h>
#include <util/arith/arith_tools.h>

// Phase 4.0 equivalence harness for the Python frontend → IREP2 migration
// (docs/roadmap/irep2-migration.md Part IV §7 Phase 4.0, item 2).
//
// This is the *durable contract regression* that Phases 4.3/4.4 validate
// against: it pins that every typet the Python frontend builds today survives
// the legacy↔IREP2 boundary losslessly. The contract is the same lossless-cache
// property unit/util/migrate.test.cpp pins for synthetic IREP2 nodes (B2,
// esbmc/esbmc#4715), specialised here to the *exact corpus* type_handler emits.
//
// Two levels are checked:
//
//  (1) IREP2-side stability (the hard contract):
//        migrate_type(migrate_type_back(migrate_type(t))) == migrate_type(t)
//      We assert IREP2 round-trip — not legacy byte-equality — because
//      migrate_type deliberately canonicalises the legacy form
//      (migrate.test.cpp §header). This is precisely what makes the
//      symbol-store IREP2 cache lossless, and what Phase 4.3 must not break
//      when it builds type2tc directly and back-migrates only at the
//      create_symbol seam.
//
//  (2) Migration-critical legacy invariants the plan calls out explicitly:
//        - python_int_typet() width is identical in *both* int-encoding modes
//          (RP4 / F-P7 / SM1): the 64-bit default and the 512-bit --ir bignum.
//        - the complex struct_type round-trips component-for-component (Q-P5).
//        - the str/char "#cpp_type" seam attribute (F-P5) survives the
//          boundary.

namespace
{
// (1) IREP2 representation of a Python type is stable under a legacy
// round-trip.
void require_irep2_stable(const typet &t)
{
  const type2tc t2 = migrate_type(t);
  const type2tc back = migrate_type(migrate_type_back(t2));
  REQUIRE(back == t2);
}
} // namespace

TEST_CASE(
  "python type corpus is IREP2-round-trip stable",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  // The scalar/composite typet corpus type_handler::get_typet emits, built the
  // same way the frontend builds it (see type_handler.cpp get_typet(string)).
  SECTION("scalar kinds")
  {
    require_irep2_stable(bool_type());           // bool
    require_irep2_stable(long_long_int_type());  // int / ord / abs
    require_irep2_stable(long_long_uint_type()); // uint / uint64 / Epoch / Slot
    require_irep2_stable(double_type());         // float
    require_irep2_stable(uint256_type());        // uint256 / BLSFieldElement
    require_irep2_stable(char_type());           // str/chr, size == 1
    require_irep2_stable(empty_typet()); // tuple / divmod / "" annotation
    require_irep2_stable(any_type());    // Any / object
  }

  SECTION("pointer kinds")
  {
    require_irep2_stable(pointer_type()); // NoneType / Optional

    code_typet code_type; // Callable
    code_type.return_type() = empty_typet();
    require_irep2_stable(pointer_typet(code_type));

    // Pointer-to-value and pointer-to-symbol: the shapes the list/annotation
    // builders emit, migrated in Phase 4.3 to pointer_type2tc + lower_to_seam.
    require_irep2_stable(pointer_typet(long_long_int_type()));
    require_irep2_stable(pointer_typet(empty_typet()));
    require_irep2_stable(
      pointer_typet(symbol_typet("tag-struct __ESBMC_PyListObj")));
  }

  SECTION("array kinds (str / bytes / type)")
  {
    // build_array(char_type(), N): array of chars backing str/bytes/type.
    require_irep2_stable(
      array_typet(char_type(), from_integer(10, size_type())));
    require_irep2_stable(
      array_typet(long_long_int_type(), from_integer(4, size_type()))); // bytes
  }

  SECTION("complex struct (Q-P5)")
  {
    require_irep2_stable(get_complex_struct_type());
  }
}

TEST_CASE(
  "python_int_typet width is preserved across the boundary (RP4)",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  // Default mode: 64-bit signed (long_long_int_type()).
  config.options.set_option("int-encoding", false);
  {
    const typet wide = type_handler::python_int_typet();
    const typet back = migrate_type_back(migrate_type(wide));
    REQUIRE(back.is_signedbv());
    REQUIRE(
      to_signedbv_type(back).get_width() == to_signedbv_type(wide).get_width());
  }

  // --ir / int-encoding mode: 512-bit bignum (kPythonBignumWidth). This width
  // is what F-P7/SM1 forbid the migration from silently changing.
  config.options.set_option("int-encoding", true);
  {
    const typet wide = type_handler::python_int_typet();
    REQUIRE(wide.is_signedbv());
    const typet back = migrate_type_back(migrate_type(wide));
    REQUIRE(back.is_signedbv());
    REQUIRE(
      to_signedbv_type(back).get_width() == to_signedbv_type(wide).get_width());
  }

  config.options.set_option("int-encoding", false);
}

TEST_CASE(
  "python_int_type2 is the IREP2 form of the Python int type",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const bool int_encoding = GENERATE(false, true);
  CAPTURE(int_encoding);
  config.options.set_option("int-encoding", int_encoding);
  const typet expected =
    int_encoding ? typet(signedbv_typet(512)) : long_long_int_type();

  CHECK(type_handler::python_int_type2() == migrate_type(expected));
  CHECK(full_eq(type_handler::python_int_typet(), expected));

  config.options.set_option("int-encoding", false);
}

TEST_CASE(
  "get_list_type2 is the IREP2 form of the pointer to the list model",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const irep_idt list_model = "tag-struct __ESBMC_PyListObj";
  contextt context;
  symbolt model;
  model.id = list_model;
  model.name = list_model;
  model.is_type = true;
  REQUIRE_FALSE(context.add(model));

  global_scope gs;
  const nlohmann::json ast = {
    {"filename", "test.py"}, {"body", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();
  const typet expected = pointer_typet(symbol_typet(list_model));

  CHECK(th.get_list_type2() == migrate_type(expected));
  CHECK(full_eq(th.get_list_type(), expected));
}

TEST_CASE(
  "get_complex_struct_type2 is the IREP2 form of the complex struct",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const typet &legacy = get_complex_struct_type();

  CHECK(get_complex_struct_type2() == migrate_type(legacy));
  // Type equality ignores some fields; the lowered struct shows them.
  CHECK(full_eq(
    migrate_type_back(get_complex_struct_type2()),
    migrate_type_back(migrate_type(legacy))));
}

TEST_CASE(
  "None and Any are pointers to bool and to the empty type",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  CHECK(pointer_type2tc(get_bool_type()) == migrate_type(none_type()));
  CHECK(pointer_type2tc(get_empty_type()) == migrate_type(any_type()));
}

TEST_CASE(
  "complex struct components survive the boundary (Q-P5)",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const struct_typet complex_type = get_complex_struct_type();
  const typet back = migrate_type_back(migrate_type(complex_type));

  REQUIRE(back.is_struct());
  const struct_typet &back_struct = to_struct_type(back);
  REQUIRE(back_struct.components().size() == 2);
  REQUIRE(back_struct.components()[0].get_name() == "real");
  REQUIRE(back_struct.components()[1].get_name() == "imag");
  REQUIRE(back_struct.components()[0].type() == double_type());
  REQUIRE(back_struct.components()[1].type() == double_type());
  REQUIRE(is_complex_type(back));
}

TEST_CASE(
  "str/char #cpp_type seam attribute handling (F-P5)",
  "[python-frontend][irep2][migrate]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  // type_handler::get_typet(str, /*size*/1) tags an 8-bit char with #cpp_type
  // "char" for C-backend compatibility. This attribute is read by shared
  // downstream passes (F-P5), and get_python_type_category tells a 1-char
  // string element from an 8-bit int by it.
  typet tagged = char_type();
  type_utils::set_cpp_type(tagged, "char");
  REQUIRE(type_utils::get_cpp_type(tagged) == "char");

  const typet back = migrate_type_back(migrate_type(tagged));

  // The underlying bit-vector (signedness + width) always survives.
  REQUIRE(back.get_bool("#signed") == tagged.get_bool("#signed"));
  REQUIRE(back.width() == tagged.width());

  // The bitvector kinds carry the spelling across the seam
  // (docs/roadmap/scope-python-irep2.md §10), so a round-tripped char is still
  // a char and Phase 4.5 need not re-attach it.
  REQUIRE(type_utils::get_cpp_type(back) == "char");
}

TEST_CASE(
  "Phase 4.3: elementary get_typet outputs are byte-identical (IREP2-internal)",
  "[python-frontend][irep2][phase4.3]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  // The elementary family now builds type2tc internally and lowers at the
  // seam; the legacy typet reaching create_symbol must be byte-identical to the
  // direct legacy builder it replaced.
  REQUIRE(th.get_typet(std::string("int")) == long_long_int_type());
  REQUIRE(
    th.get_typet(std::string("GeneralizedIndex")) == long_long_int_type());
  REQUIRE(th.get_typet(std::string("uint")) == long_long_uint_type());
  REQUIRE(th.get_typet(std::string("uint64")) == long_long_uint_type());
  REQUIRE(th.get_typet(std::string("Epoch")) == long_long_uint_type());
  REQUIRE(th.get_typet(std::string("bool")) == bool_type());
  REQUIRE(th.get_typet(std::string("uint256")) == uint256_type());
  REQUIRE(th.get_typet(std::string("BLSFieldElement")) == uint256_type());

  // str/size==1: an 8-bit char carrying #cpp_type "char" (F-P5). Both the
  // bit-vector and the hint must match the legacy builder byte-for-byte.
  typet expected_char = char_type();
  type_utils::set_cpp_type(expected_char, "char");
  const typet got_char = th.get_typet(std::string("str"), 1);
  REQUIRE(got_char == expected_char);
  REQUIRE(type_utils::get_cpp_type(got_char) == "char");
}

TEST_CASE(
  "Phase 4.3: float get_typet output is byte-identical (IREP2-internal)",
  "[python-frontend][irep2][phase4.3]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  // The float family now builds double_type2() internally and lowers at the
  // seam; the legacy typet reaching create_symbol must be byte-identical to the
  // double_type() builder it replaced. double_type2() honours the same
  // use_fixed_for_float config branch as double_type() (c_types.cpp), so the
  // result matches in both floatbv and fixedbv modes.
  REQUIRE(th.get_typet(std::string("float")) == double_type());
}

TEST_CASE(
  "Phase 4.3: build_array output is byte-identical (IREP2-internal)",
  "[python-frontend][irep2][phase4.3]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  // build_array now constructs array_type2tc internally (element type migrated
  // in, size a platform word-width unsignedbv constant) and lowers at the seam.
  // The legacy array_typet reaching create_symbol must be byte-identical to the
  // direct array_typet(sub_type, constant_exprt) builder it replaced — for both
  // the char backing of str/bytes/type and the int backing of bytearrays.
  auto legacy_array = [](const typet &sub, size_t n) {
    return array_typet(sub, from_integer(n, size_type()));
  };

  REQUIRE(th.build_array(char_type(), 0) == legacy_array(char_type(), 0));
  REQUIRE(th.build_array(char_type(), 10) == legacy_array(char_type(), 10));
  REQUIRE(
    th.build_array(long_long_int_type(), 4) ==
    legacy_array(long_long_int_type(), 4));
  // A large size exercises the BigInt size path.
  REQUIRE(
    th.build_array(char_type(), 100000) == legacy_array(char_type(), 100000));
}

TEST_CASE(
  "Phase 4.3: pointer-family builders are byte-identical (IREP2-internal)",
  "[python-frontend][irep2][phase4.3]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  // NoneType / Optional: get_typet now builds the pointer-width unsigned
  // integer IREP2-internal (unsignedbv_type2tc) and lowers at the seam. The
  // legacy result must be byte-identical to the pointer_type() helper it
  // replaced.
  REQUIRE(th.get_typet(std::string("NoneType")) == pointer_type());
  REQUIRE(th.get_typet(std::string("Optional")) == pointer_type());

  // The annotation pointer sites build pointer_type2tc and
  // lower at the seam, but require a populated symbol table to reach directly;
  // the full regression suite exercises them. Here we pin the *pattern* those
  // sites use is byte-identical to the pointer_typet constructor it replaced:
  // pointer-to-value (migrated subtype) and pointer-to-symbol (native subtype).
  auto lowered_ptr = [](const type2tc &sub) {
    return migrate_type_back(pointer_type2tc(sub));
  };
  REQUIRE(
    lowered_ptr(migrate_type(long_long_int_type())) ==
    pointer_typet(long_long_int_type()));
  REQUIRE(
    lowered_ptr(migrate_type(empty_typet())) == pointer_typet(empty_typet()));
  REQUIRE(
    lowered_ptr(symbol_type2tc("tag-struct __ESBMC_PyListObj")) ==
    pointer_typet(symbol_typet("tag-struct __ESBMC_PyListObj")));
}

TEST_CASE(
  "Phase 4.3: Callable function-pointer is IREP2-equivalent to legacy",
  "[python-frontend][irep2][phase4.3]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  // Callable builds a pointer to a generic no-argument code type via
  // code_type2tc + lower_to_seam. This is the one pointer/function-family case
  // that is *not* raw byte-identical to the legacy pointer_typet(code_typet):
  // the legacy source never touches code_typet::arguments(), so it has no
  // `arguments` sub, whereas migrate_type_back always writes an (empty) one.
  //
  // The contract that matters is the harness's level-(1) IREP2 contract (see
  // file header): migrate_type canonicalises the empty arguments list, so the
  // IREP2 type symex consumes is *identical* to the legacy form's. The leftover
  // empty `arguments` sub on the lowered typet is normalised by goto-convert
  // (verified GOTO-identical end-to-end), so behaviour is unchanged.
  code_typet legacy_code;
  legacy_code.return_type() = empty_typet();
  const typet legacy = pointer_typet(legacy_code);
  const typet migrated = th.get_typet(std::string("Callable"));

  // (1) Identical IREP2 representation — the type that reaches symex.
  REQUIRE(migrate_type(migrated) == migrate_type(legacy));

  // (2) IREP2-round-trip stable (the lossless-cache contract).
  REQUIRE(
    migrate_type(migrate_type_back(migrate_type(migrated))) ==
    migrate_type(migrated));
}

TEST_CASE(
  "is_char_storage agrees on the legacy and IREP2 form",
  "[python-frontend][irep2][char-storage]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const typet numpy_int8 = type_utils::numpy_integer_type(signedbv_typet(8));
  const std::vector<typet> types = {
    char_type(),
    numpy_int8,
    signedbv_typet(32),
    bool_typet(),
    pointer_typet(char_type()),
    array_typet(char_type(), from_integer(4, size_type()))};

  for (const typet &t : types)
    REQUIRE(
      type_utils::is_char_storage(migrate_type(t)) ==
      type_utils::is_char_storage(t));

  REQUIRE(type_utils::is_char_storage(migrate_type(char_type())));
  REQUIRE_FALSE(type_utils::is_char_storage(migrate_type(numpy_int8)));
  REQUIRE_FALSE(type_utils::is_char_storage(migrate_type(signedbv_typet(32))));
}

TEST_CASE(
  "is_string_type agrees on the legacy and IREP2 form",
  "[python-frontend][irep2][string-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const typet numpy_int8 = type_utils::numpy_integer_type(signedbv_typet(8));
  const typet char_array =
    array_typet(char_type(), from_integer(4, size_type()));
  const std::vector<typet> types = {
    char_type(),
    char_array,
    pointer_typet(char_type()),
    pointer_typet(char_array),
    array_typet(numpy_int8, from_integer(4, size_type())),
    pointer_typet(numpy_int8),
    pointer_typet(signedbv_typet(32)),
    array_typet(char_array, from_integer(2, size_type())),
    bool_typet()};

  for (const typet &t : types)
    REQUIRE(
      type_utils::is_string_type(migrate_type(t)) ==
      type_utils::is_string_type(t));

  REQUIRE(type_utils::is_string_type(migrate_type(char_array)));
  REQUIRE(type_utils::is_string_type(migrate_type(pointer_typet(char_array))));
  REQUIRE_FALSE(
    type_utils::is_string_type(
      migrate_type(array_typet(numpy_int8, from_integer(4, size_type())))));
  REQUIRE_FALSE(type_utils::is_string_type(migrate_type(char_type())));
}

TEST_CASE(
  "type_utils scalar tests classify each Python type",
  "[python-frontend][irep2][scalar-tests]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  struct expectation
  {
    typet type;
    bool is_char, is_number, is_numpy_scalar;
  };
  typet char_tag = char_type();
  type_utils::set_cpp_type(char_tag, "char");
  typet unsigned_char_tag = unsignedbv_typet(8);
  type_utils::set_cpp_type(unsigned_char_tag, "char");
  // A tag counts on an integer only.
  typet tagged_pointer = pointer_typet(signedbv_typet(8));
  type_utils::set_cpp_type(tagged_pointer, "char");
  const symbol_exprt length("n", size_type());
  const typet unsized = array_typet(signedbv_typet(64), nil_exprt());
  struct_typet holds_unsized;
  holds_unsized.components().emplace_back("a", "a", unsized);
  code_typet returns_unsized;
  returns_unsized.return_type() = unsized;

  const std::vector<expectation> cases = {
    {char_type(), false, true, false},
    {char_tag, true, true, false},
    {unsigned_char_tag, true, true, false},
    {signedbv_typet(8), false, true, false},
    {long_long_int_type(), false, true, false},
    {type_utils::numpy_integer_type(signedbv_typet(8)), false, true, true},
    {type_utils::numpy_integer_type(unsignedbv_typet(64)), false, true, true},
    {bool_typet(), false, true, false},
    {build_float_type(16), false, true, true},
    {build_float_type(32), false, true, true},
    {build_float_type(64), false, true, false},
    {get_complex64_struct_type(), false, false, true},
    {get_complex_struct_type(), false, false, false},
    {tagged_pointer, false, false, false},
    {array_typet(char_type(), from_integer(4, size_type())),
     false,
     false,
     false},
    {array_typet(signedbv_typet(64), length), false, false, false},
    {unsized, false, false, false},
    {pointer_typet(unsized), false, false, false},
    {holds_unsized, false, false, false},
    {returns_unsized, false, false, false},
    {empty_typet(), false, false, false},
    {typet(), false, false, false},
    {static_cast<const typet &>(get_nil_irep()), false, false, false}};

  for (const expectation &c : cases)
  {
    INFO(c.type.pretty());
    REQUIRE(type_utils::is_char_type(c.type) == c.is_char);
    REQUIRE(type_utils::is_number_type(c.type) == c.is_number);
    REQUIRE(type_utils::is_numpy_scalar_type(c.type) == c.is_numpy_scalar);

    const exprt value("symbol", c.type);
    const exprt number("symbol", double_type());
    REQUIRE(type_utils::is_float_vs_char(value, number) == c.is_char);
    REQUIRE(type_utils::is_float_vs_char(number, value) == c.is_char);
  }
}

TEST_CASE(
  "the character tests tell a str's character from an 8-bit number",
  "[python-frontend][irep2][char-storage]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  struct expectation
  {
    typet type;
    bool is_integer, is_storage, is_fixed_width;
  };
  typet char_tag = char_type();
  type_utils::set_cpp_type(char_tag, "char");
  typet const_char = char_type();
  const_char.cmt_constant(true);
  typet uint64_tag = unsignedbv_typet(64);
  type_utils::set_cpp_type(uint64_tag, "fixed_width_unsigned");
  const typet other_sign = char_type().id() == typet::t_signedbv
                             ? typet(unsignedbv_typet(8))
                             : typet(signedbv_typet(8));
  const typet unsized = array_typet(char_type(), nil_exprt());
  struct_typet holds_unsized;
  holds_unsized.components().emplace_back("a", "a", unsized);
  code_typet returns_unsized;
  returns_unsized.return_type() = unsized;
  union_typet union_of_unsized;
  union_of_unsized.components().emplace_back("a", "a", unsized);

  const std::vector<expectation> cases = {
    {char_type(), true, true, false},
    {char_tag, true, true, false},
    {const_char, true, true, false},
    {type_utils::numpy_integer_type(char_type()), true, false, false},
    {other_sign, false, false, false},
    {signedbv_typet(7), false, false, false},
    {signedbv_typet(9), false, false, false},
    {bool_typet(), false, false, false},
    {double_type(), false, false, false},
    {uint64_tag, false, false, true},
    {unsignedbv_typet(64), false, false, false},
    {unsized, false, false, false},
    {pointer_typet(char_type()), false, false, false},
    {holds_unsized, false, false, false},
    {union_of_unsized, false, false, false},
    {returns_unsized, false, false, false},
    {empty_typet(), false, false, false},
    {typet(), false, false, false},
    {static_cast<const typet &>(get_nil_irep()), false, false, false}};

  for (const expectation &c : cases)
  {
    INFO(c.type.pretty());
    REQUIRE(type_utils::is_char_integer(c.type) == c.is_integer);
    REQUIRE(type_utils::is_char_storage(c.type) == c.is_storage);
    REQUIRE(type_utils::is_fixed_width_unsigned(c.type) == c.is_fixed_width);
  }

  REQUIRE(type_utils::is_string_type(unsized));
  REQUIRE(type_utils::is_string_type(pointer_typet(unsized)));
}

TEST_CASE(
  "is_void_pointer accepts only a pointer to the empty type",
  "[python-frontend][irep2][void-pointer]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const typet unsized = array_typet(signedbv_typet(64), nil_exprt());
  struct_typet holds_unsized;
  holds_unsized.components().emplace_back("a", "a", unsized);
  code_typet returns_unsized;
  returns_unsized.return_type() = unsized;

  using python_expr::is_void_pointer;
  REQUIRE(is_void_pointer(any_type()));
  REQUIRE(is_void_pointer(migrate_type(any_type())));
  REQUIRE_FALSE(is_void_pointer(type2tc()));

  const std::vector<typet> others = {
    empty_typet(),
    bool_typet(),
    long_long_int_type(),
    none_type(),
    array_typet(empty_typet(), from_integer(4, size_type())),
    pointer_typet(char_type()),
    pointer_typet(any_type()),
    pointer_typet(symbol_typet("tag-A")),
    pointer_typet(array_typet(char_type(), from_integer(4, size_type()))),
    pointer_typet(code_typet())};
  for (const typet &t : others)
  {
    INFO(t.pretty());
    REQUIRE_FALSE(is_void_pointer(t));
    REQUIRE_FALSE(is_void_pointer(migrate_type(t)));
  }

  // migrate_type crashes on these or reads them as empty.
  const std::vector<typet> not_migrated = {
    typet(),
    static_cast<const typet &>(get_nil_irep()),
    typet("pointer"),
    pointer_typet(static_cast<const typet &>(get_nil_irep())),
    unsized,
    pointer_typet(unsized),
    pointer_typet(pointer_typet(unsized)),
    pointer_typet(holds_unsized),
    pointer_typet(returns_unsized)};
  for (const typet &t : not_migrated)
  {
    INFO(t.pretty());
    REQUIRE_FALSE(is_void_pointer(t));
  }
}

TEST_CASE(
  "is_none_type accepts only a pointer to bool",
  "[python-frontend][irep2][none-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  REQUIRE(type_utils::is_none_type(none_type()));
  typet tagged_bool = bool_typet();
  tagged_bool.cmt_constant(true);
  REQUIRE(type_utils::is_none_type(pointer_typet(tagged_bool)));

  const typet bool_array =
    array_typet(bool_typet(), from_integer(4, size_type()));
  // migrate_type crashes on an array without a size.
  const typet unsized = array_typet(bool_typet(), nil_exprt());
  struct_typet holds_unsized;
  holds_unsized.components().emplace_back("a", "a", unsized);
  const std::vector<typet> others = {
    bool_typet(),
    empty_typet(),
    any_type(),
    bool_array,
    pointer_typet(bool_array),
    pointer_typet(none_type()),
    pointer_typet(long_long_int_type()),
    pointer_typet(unsignedbv_typet(1)),
    pointer_typet(symbol_typet("tag-A")),
    pointer_typet(code_typet()),
    typet(),
    static_cast<const typet &>(get_nil_irep()),
    typet("pointer"),
    pointer_typet(static_cast<const typet &>(get_nil_irep())),
    unsized,
    pointer_typet(unsized),
    pointer_typet(pointer_typet(unsized)),
    pointer_typet(holds_unsized)};
  for (const typet &t : others)
  {
    INFO(t.pretty());
    REQUIRE_FALSE(type_utils::is_none_type(t));
  }
}

TEST_CASE(
  "returns_no_value accepts None and a missing return type",
  "[python-frontend][irep2][none-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  REQUIRE(type_utils::returns_no_value(none_type()));
  REQUIRE(type_utils::returns_no_value(empty_typet()));
  REQUIRE(
    type_utils::returns_no_value(static_cast<const typet &>(get_nil_irep())));

  // migrate_type crashes on an array without a size.
  const typet unsized = array_typet(bool_typet(), nil_exprt());
  const std::vector<typet> values = {
    typet(),
    bool_typet(),
    long_long_int_type(),
    any_type(),
    unsized,
    pointer_typet(unsized),
    pointer_typet(none_type()),
    pointer_typet(symbol_typet("tag-A"))};
  for (const typet &t : values)
  {
    INFO(t.pretty());
    REQUIRE_FALSE(type_utils::returns_no_value(t));
  }
}

TEST_CASE(
  "type_handler scalar and str tests agree on the legacy and IREP2 form",
  "[python-frontend][irep2][type-handler]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  const typet char_array =
    array_typet(char_type(), from_integer(4, size_type()));
  const std::vector<typet> types = {
    char_type(),
    char_array,
    pointer_typet(char_type()),
    pointer_typet(char_array),
    pointer_typet(signedbv_typet(32)),
    array_typet(signedbv_typet(32), from_integer(4, size_type())),
    signedbv_typet(8),
    signedbv_typet(16),
    signedbv_typet(64),
    unsignedbv_typet(8),
    unsignedbv_typet(16),
    double_type(),
    bool_type(),
    empty_typet()};

  for (const typet &t : types)
  {
    REQUIRE(th.is_string_type(migrate_type(t)) == th.is_string_type(t));
    REQUIRE(
      th.is_numeric_scalar_type(migrate_type(t)) ==
      th.is_numeric_scalar_type(t));
  }

  REQUIRE(th.is_string_type(migrate_type(char_array)));
  REQUIRE(th.is_string_type(migrate_type(pointer_typet(char_type()))));
  REQUIRE_FALSE(th.is_string_type(migrate_type(pointer_typet(char_array))));
  REQUIRE(th.is_numeric_scalar_type(migrate_type(bool_type())));
  REQUIRE(th.is_numeric_scalar_type(migrate_type(signedbv_typet(16))));
  REQUIRE_FALSE(th.is_numeric_scalar_type(migrate_type(signedbv_typet(8))));
  REQUIRE_FALSE(th.is_numeric_scalar_type(migrate_type(char_array)));
}

TEST_CASE(
  "the scalar type tests name exactly one Python type",
  "[python-frontend][irep2][scalar-types]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));
  const bool int_encoding = GENERATE(false, true);
  config.options.set_option("int-encoding", int_encoding);

  contextt context;
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const type_handler &th = converter.get_type_handler();

  struct scalar_case
  {
    typet type;
    std::string name;
    bool optional;
  };
  // migrate_type crashes on an array of unknown size.
  const std::vector<scalar_case> cases = {
    {bool_type(), "bool", true},
    {long_long_int_type(), "int", true},
    {signedbv_typet(512), int_encoding ? "int" : "", false},
    {long_long_uint_type(), "uint64", true},
    {double_type(), "float", true},
    {uint256_type(), "uint256", false},
    {float_type(), "", false},
    {int_type(), "", false},
    {char_type(), "", false},
    {empty_typet(), "", false},
    {any_type(), "", false},
    {pointer_typet(double_type()), "", false},
    {array_typet(int_type(), from_integer(4, size_type())), "bytes", false},
    {array_typet(long_long_int_type(), from_integer(4, size_type())),
     "",
     false},
    {array_typet(int_type(), nil_exprt()), "bytes", false},
    {static_cast<const typet &>(get_nil_irep()), "", false},
    {typet(), "", false}};
  for (const scalar_case &c : cases)
  {
    INFO(c.type.pretty());
    REQUIRE(th.type_to_string(c.type) == c.name);
    REQUIRE(type_utils::is_optional_scalar(c.type) == c.optional);
    REQUIRE(
      type_utils::is_bytes_value(pointer_typet(c.type)) ==
      (c.type == long_long_int_type()));
    // size_t and int are what len() and str.find() return.
    const bool stored_as_int =
      c.name == "int" || c.type == size_type() || c.type == int_type();
    REQUIRE(
      type_handler::int_storage_type(c.type) ==
      (stored_as_int ? long_long_int_type() : c.type));
  }

  typet declared_uint64 = unsignedbv_typet(64);
  type_utils::set_cpp_type(declared_uint64, "fixed_width_unsigned");
  REQUIRE(type_handler::int_storage_type(declared_uint64) == declared_uint64);

  config.options.set_option("int-encoding", false);
}

TEST_CASE(
  "is_tuple_type accepts only a struct tagged as a tuple",
  "[python-frontend][irep2][tuple-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.components().emplace_back("element_0", "element_0", long_long_int_type());
    t.tag(tag);
    return t;
  };

  for (const typet &t :
       std::vector<typet>{tagged("tag-tuple"), tagged("tag-tuple_signedbv_64")})
  {
    INFO(t.pretty());
    REQUIRE(tuple_handler::is_tuple_type(t));
    REQUIRE(tuple_handler::is_tuple_type(migrate_type(t)));
  }

  // A Python class is tagged with its bare name, which may start with "tuple".
  for (const typet &t : std::vector<typet>{
         tagged("tuple"),
         tagged("tuple_pair"),
         tagged("tag-Optional_signedbv_64"),
         tagged("__python_dict__"),
         struct_typet(),
         symbol_typet("tag-tuple"),
         pointer_typet(tagged("tag-tuple")),
         array_typet(tagged("tag-tuple"), from_integer(4, size_type())),
         any_type(),
         long_long_int_type()})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(tuple_handler::is_tuple_type(t));
    REQUIRE_FALSE(tuple_handler::is_tuple_type(migrate_type(t)));
  }

  // migrate_type crashes on an array without a size and on a nil type.
  union_typet union_type;
  union_type.tag("tag-tuple");
  for (const typet &t : std::vector<typet>{
         union_type,
         array_typet(tagged("tag-tuple"), nil_exprt()),
         typet(),
         static_cast<const typet &>(get_nil_irep())})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(tuple_handler::is_tuple_type(t));
  }
}

TEST_CASE(
  "is_dict_type accepts only the struct named as the dict model",
  "[python-frontend][irep2][dict-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.components().emplace_back("keys", "keys", long_long_int_type());
    t.tag(tag);
    return t;
  };

  contextt ctx;
  // get_dict_struct_type() needs the list model.
  symbolt list_model;
  list_model.id = "tag-struct __ESBMC_PyListObj";
  list_model.name = "struct __ESBMC_PyListObj";
  list_model.is_type = true;
  REQUIRE_FALSE(ctx.add(list_model));
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter conv(ctx, &ast, gs);

  // The type is built on the first call and read from its symbol on the next.
  const typet built = conv.get_dict_handler()->get_dict_struct_type();
  const typet stored = conv.get_dict_handler()->get_dict_struct_type();
  for (const typet &t :
       std::vector<typet>{built, stored, tagged("__python_dict__")})
  {
    INFO(t.pretty());
    REQUIRE(python_dict_handler::is_dict_type(t));
    REQUIRE(python_dict_handler::is_dict_type(migrate_type(t)));
  }

  union_typet union_type;
  union_type.tag("__python_dict__");

  for (const typet &t : std::vector<typet>{
         tagged("__python_dict__pair"),
         tagged("my__python_dict__"),
         tagged("tag-__python_dict__"),
         tagged("dict"),
         struct_typet(),
         symbol_typet("tag-__python_dict__"),
         pointer_typet(built),
         array_typet(built, from_integer(4, size_type())),
         any_type(),
         long_long_int_type(),
         union_type,
         typet(),
         static_cast<const typet &>(get_nil_irep())})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(python_dict_handler::is_dict_type(t));
    REQUIRE_FALSE(python_dict_handler::is_dict_type(migrate_type(t)));
  }

  // migrate_type crashes on an array without a size.
  const array_typet unsized(built, nil_exprt());
  struct_typet holds_unsized = tagged("Holder");
  holds_unsized.components().emplace_back("a", "a", unsized);
  for (const typet &t : std::vector<typet>{unsized, holds_unsized})
    REQUIRE_FALSE(python_dict_handler::is_dict_type(t));
}

TEST_CASE(
  "is_optional_struct accepts only the struct of an Optional scalar",
  "[python-frontend][irep2][optional-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.components().emplace_back("value", "value", long_long_int_type());
    t.tag(tag);
    return t;
  };

  contextt ctx;
  global_scope gs;
  const nlohmann::json ast = {
    {"filename", "test.py"}, {"body", nlohmann::json::array()}};
  python_converter conv(ctx, &ast, gs);
  type_handler th(conv);

  for (const typet &t : std::vector<typet>{
         th.build_optional_type(long_long_int_type()),
         th.build_optional_type(bool_typet()),
         tagged("tag-Optional_")})
  {
    INFO(t.pretty());
    REQUIRE(type_utils::is_optional_struct(t));
    REQUIRE(type_utils::is_optional_struct(migrate_type(t)));
  }

  union_typet union_type;
  union_type.tag("tag-Optional_signedbv_64");

  // A Python class is tagged with its bare name.
  for (const typet &t : std::vector<typet>{
         tagged("Optional_pair"),
         tagged("tag-Optional"),
         tagged("tag-tuple"),
         tagged("__python_dict__"),
         struct_typet(),
         symbol_typet("tag-Optional_signedbv_64"),
         pointer_typet(tagged("tag-Optional_signedbv_64")),
         array_typet(
           tagged("tag-Optional_signedbv_64"), from_integer(4, size_type())),
         any_type(),
         long_long_int_type(),
         union_type,
         typet(),
         static_cast<const typet &>(get_nil_irep())})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(type_utils::is_optional_struct(t));
    REQUIRE_FALSE(type_utils::is_optional_struct(migrate_type(t)));
  }

  // migrate_type crashes on an array without a size.
  const array_typet unsized(tagged("tag-Optional_signedbv_64"), nil_exprt());
  REQUIRE_FALSE(type_utils::is_optional_struct(unsized));
  struct_typet holds_unsized = tagged("tag-Optional_array");
  holds_unsized.components().emplace_back("a", "a", unsized);
  REQUIRE(type_utils::is_optional_struct(holds_unsized));
}

TEST_CASE(
  "should_skip_type_assertion skips only an annotation without a check",
  "[python-frontend][irep2][optional-struct]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.components().emplace_back("v", "v", int_type());
    t.tag(tag);
    return t;
  };

  for (const typet &t : std::vector<typet>{
         typet(),
         static_cast<const typet &>(get_nil_irep()),
         empty_typet(),
         any_type(),
         tagged("tag-Optional_signedbv_64")})
  {
    INFO(t.pretty());
    REQUIRE(type_utils::should_skip_type_assertion(t));
    REQUIRE(should_skip_type_assertion(migrate_type(t)));
  }
  REQUIRE(should_skip_type_assertion(type2tc()));

  for (const typet &t : std::vector<typet>{
         none_type(),
         long_long_int_type(),
         bool_typet(),
         double_type(),
         gen_pointer_type(char_type()),
         array_typet(char_type(), from_integer(4, size_type())),
         tagged("tag-tuple_int"),
         tagged("Optional_pair"),
         symbol_typet("tag-Optional_signedbv_64"),
         pointer_typet(tagged("tag-Optional_signedbv_64")),
         pointer_typet(symbol_typet("tag-Point"))})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(type_utils::should_skip_type_assertion(t));
    REQUIRE_FALSE(should_skip_type_assertion(migrate_type(t)));
  }

  // migrate_type crashes on an array without a size.
  const array_typet unsized(char_type(), nil_exprt());
  REQUIRE_FALSE(type_utils::should_skip_type_assertion(unsized));
  REQUIRE_FALSE(type_utils::should_skip_type_assertion(pointer_typet(unsized)));
}

TEST_CASE(
  "python_none_check reads the Optional struct a value is or points to",
  "[python-frontend][irep2][optional-struct]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt ctx;
  const namespacet ns(ctx);
  const type2tc optional = struct_type2tc(
    std::vector<type2tc>{get_bool_type(), get_int64_type()},
    std::vector<irep_idt>{"is_none", "value"},
    std::vector<irep_idt>{"is_none", "value"},
    "tag-Optional_signedbv_64");
  REQUIRE(optional_value_type(optional) == get_int64_type());

  const expr2tc held = symbol2tc(optional, "held");
  REQUIRE(python_optional_struct(held, ns) == held);
  REQUIRE(
    python_none_check(held, ns) == member2tc(get_bool_type(), held, "is_none"));

  const expr2tc to_held = symbol2tc(pointer_type2tc(optional), "to_held");
  const expr2tc pointee = dereference2tc(optional, to_held);
  REQUIRE(python_optional_struct(to_held, ns) == pointee);
  REQUIRE(
    python_none_check(to_held, ns) ==
    member2tc(get_bool_type(), pointee, "is_none"));

  const expr2tc pointer =
    symbol2tc(pointer_type2tc(get_int64_type()), "pointer");
  REQUIRE(is_nil_expr(python_optional_struct(pointer, ns)));
  REQUIRE(
    python_none_check(pointer, ns) ==
    equality2tc(pointer, gen_zero(pointer->type)));

  const expr2tc number = symbol2tc(get_int64_type(), "number");
  REQUIRE(is_nil_expr(python_optional_struct(number, ns)));
  REQUIRE(is_nil_expr(python_none_check(number, ns)));
}

TEST_CASE(
  "the class value and mask rows tests accept only their own struct",
  "[python-frontend][irep2][model-struct]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.components().emplace_back("id", "id", int_type());
    t.tag(tag);
    return t;
  };
  const auto is_class_value = [](const auto &t) {
    return type_handler::is_class_value_type(t);
  };
  const auto is_mask_rows = [](const auto &t) {
    return python_list::is_bool_mask_rows_type(t);
  };

  const typet class_value = type_handler::class_value_type();
  const typet mask_rows = tagged("tag-numpy_bool_mask_rows_array_3");
  REQUIRE(is_class_value(class_value));
  REQUIRE(is_class_value(migrate_type(class_value)));
  REQUIRE(is_mask_rows(mask_rows));
  REQUIRE(is_mask_rows(migrate_type(mask_rows)));
  REQUIRE_FALSE(is_class_value(mask_rows));
  REQUIRE_FALSE(is_mask_rows(class_value));

  union_typet class_union;
  class_union.tag("__ESBMC_PyClass");
  union_typet mask_union;
  mask_union.tag("tag-numpy_bool_mask_rows");

  for (const typet &t : std::vector<typet>{
         tagged("__ESBMC_PyClassroom"),
         tagged("tag-__ESBMC_PyClass"),
         tagged("numpy_bool_mask_rows"),
         tagged("my_tag-numpy_bool_mask_rows"),
         struct_typet(),
         symbol_typet("__ESBMC_PyClass"),
         symbol_typet("tag-numpy_bool_mask_rows"),
         pointer_typet(class_value),
         pointer_typet(mask_rows),
         array_typet(class_value, from_integer(4, size_type())),
         any_type(),
         long_long_int_type(),
         class_union,
         mask_union,
         typet(),
         static_cast<const typet &>(get_nil_irep())})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(is_class_value(t));
    REQUIRE_FALSE(is_class_value(migrate_type(t)));
    REQUIRE_FALSE(is_mask_rows(t));
    REQUIRE_FALSE(is_mask_rows(migrate_type(t)));
  }

  // migrate_type crashes on an array without a size.
  struct_typet holds_unsized = tagged("Holder");
  holds_unsized.components().emplace_back(
    "a", "a", array_typet(class_value, nil_exprt()));
  REQUIRE_FALSE(is_class_value(holds_unsized));
  REQUIRE_FALSE(is_mask_rows(holds_unsized));
}

TEST_CASE(
  "is_empty_user_class_object_type accepts only a class without fields",
  "[python-frontend][irep2][model-struct]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  const namespacet ns(context);
  const auto is_empty_class = [&ns](const typet &t) {
    return python_list_detail::is_empty_user_class_object_type(t, ns);
  };
  const auto tagged = [](const char *tag) {
    struct_typet t;
    t.tag(tag);
    return t;
  };

  REQUIRE(is_empty_class(tagged("Token")));
  symbolt token;
  token.id = "tag-Token";
  token.name = "Token";
  token.is_type = true;
  token.set_type(tagged("Token"));
  REQUIRE_FALSE(context.add(token));
  REQUIRE(is_empty_class(symbol_typet("tag-Token")));

  struct_typet with_field = tagged("Token");
  with_field.components().emplace_back("size", "size", int_type());
  // migrate_type crashes on an array without a size.
  struct_typet holds_unsized = tagged("Token");
  holds_unsized.components().emplace_back(
    "a", "a", array_typet(int_type(), nil_exprt()));
  struct_typet aggregate = tagged("tag-tuple");
  set_python_aggregate_kind(aggregate, "tuple");

  for (const typet &t : std::vector<typet>{
         with_field,
         holds_unsized,
         aggregate,
         struct_typet(),
         tagged("struct __ESBMC_PyListObj"),
         tagged("__ESBMC_Token"),
         pointer_typet(tagged("Token")),
         long_long_int_type(),
         typet()})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(is_empty_class(t));
  }
}

TEST_CASE(
  "is_tagged_scalar_type accepts only the tagged object symbol",
  "[python-frontend][irep2][tagged-type]")
{
  typet tagged = symbol_typet("tag-struct __ESBMC_PyObj");
  REQUIRE(type_handler::is_tagged_scalar_type(tagged));
  tagged.cmt_constant(true);
  REQUIRE(type_handler::is_tagged_scalar_type(tagged));

  struct_typet resolved;
  resolved.tag("struct __ESBMC_PyObj");
  for (const typet &t : std::vector<typet>{
         pointer_typet(tagged),
         array_typet(tagged, from_integer(4, size_type())),
         array_typet(tagged, nil_exprt()),
         symbol_typet("tag-struct __ESBMC_PyListObj"),
         resolved,
         any_type(),
         long_long_int_type(),
         typet(),
         typet("symbol"),
         static_cast<const typet &>(get_nil_irep())})
  {
    INFO(t.pretty());
    REQUIRE_FALSE(type_handler::is_tagged_scalar_type(t));
  }
}

TEST_CASE(
  "is_list_type accepts only a pointer to the list model",
  "[python-frontend][irep2][list-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  symbolt list_model;
  list_model.id = "tag-struct __ESBMC_PyListObj";
  list_model.name = "struct __ESBMC_PyListObj";
  list_model.is_type = true;
  REQUIRE_FALSE(context.add(list_model));
  global_scope gs;
  const nlohmann::json ast = {
    {"_type", "Module"},
    {"body", nlohmann::json::array()},
    {"filename", "test.py"},
    {"type_ignores", nlohmann::json::array()}};
  python_converter converter(context, &ast, gs);
  const typet list_type = converter.get_type_handler().get_list_type();

  REQUIRE(type_handler::is_list_type(list_type));
  typet tagged = list_type;
  tagged.cmt_constant(true);
  tagged.subtype().cmt_constant(true);
  REQUIRE(tagged == list_type);
  REQUIRE(type_handler::is_list_type(tagged));
  REQUIRE(type_handler::is_list_model(tagged));
  REQUIRE(type_handler::is_list_model(tagged.subtype()));

  // migrate_type crashes on an array without a size.
  const typet unsized = array_typet(list_type, nil_exprt());
  const std::vector<typet> others = {
    list_type.subtype(),
    pointer_typet(list_type),
    array_typet(list_type, from_integer(4, size_type())),
    pointer_typet(symbol_typet("tag-struct __ESBMC_PyObj")),
    pointer_typet(struct_typet()),
    pointer_typet(code_typet()),
    any_type(),
    none_type(),
    long_long_int_type(),
    typet(),
    static_cast<const typet &>(get_nil_irep()),
    typet("pointer"),
    pointer_typet(static_cast<const typet &>(get_nil_irep())),
    unsized,
    pointer_typet(unsized)};
  for (const typet &t : others)
  {
    INFO(t.pretty());
    REQUIRE_FALSE(type_handler::is_list_type(t));
    REQUIRE(type_handler::is_list_model(t) == (t == list_type.subtype()));
    REQUIRE(t != list_type);
  }
}

TEST_CASE(
  "class_name_of reads the name of a struct and of a reference to one",
  "[python-frontend][irep2][class-name]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto name = [](const typet &t) {
    const std::string cls = python_converter::class_name_of(t);
    REQUIRE(python_converter::class_name_of(migrate_type(t)) == cls);
    return cls;
  };
  struct_typet point;
  REQUIRE(name(point).empty());
  point.tag("Point");
  REQUIRE(name(point) == "Point");
  REQUIRE(name(symbol_typet("tag-Point")) == "Point");
  REQUIRE(name(symbol_typet("Point")) == "Point");
  point.tag("tag-Point");
  REQUIRE(name(point) == "Point");
  point.tag("Pointtag-");
  REQUIRE(name(point) == "Pointtag-");

  REQUIRE(name(pointer_typet(symbol_typet("tag-Point"))).empty());
  REQUIRE(name(long_long_int_type()).empty());
  REQUIRE(python_converter::class_name_of(typet()).empty());

  // migrate_type crashes on an array without a size.
  struct_typet holds_unsized;
  holds_unsized.tag("Holder");
  holds_unsized.components().emplace_back(
    "a", "a", array_typet(char_type(), nil_exprt()));
  REQUIRE(python_converter::class_name_of(holds_unsized) == "Holder");
}

TEST_CASE(
  "struct_name_of gives the name of a struct and nothing else",
  "[python-frontend][irep2][struct-name]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  struct_typet pair;
  pair.tag("tag-Pair");
  // migrate_type crashes on an array without a size.
  struct_typet holds_unsized = pair;
  holds_unsized.components().emplace_back(
    "a", "a", array_typet(int_type(), nil_exprt()));
  for (const typet &t : std::vector<typet>{pair, holds_unsized})
    REQUIRE(struct_name_of(t) == "tag-Pair");

  union_typet union_type;
  union_type.tag("tag-Pair");
  for (const typet &t : std::vector<typet>{
         struct_typet(),
         union_type,
         symbol_typet("tag-Pair"),
         pointer_typet(pair),
         array_typet(pair, from_integer(4, size_type())),
         typet(),
         static_cast<const typet &>(get_nil_irep())})
  {
    INFO(t.pretty());
    REQUIRE(struct_name_of(t).empty());
  }
}

TEST_CASE(
  "function_type2 gives the type of a migrated code_typet",
  "[python-frontend][irep2][function-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  const auto same = [](const type2tc &built, const code_typet &legacy) {
    const type2tc migrated = migrate_type(legacy);
    REQUIRE(built == migrated);
    REQUIRE(full_eq(migrate_type_back(built), migrate_type_back(migrated)));
  };

  code_typet no_arguments;
  no_arguments.return_type() = empty_typet();
  same(function_type2(get_empty_type()), no_arguments);

  code_typet scalars;
  scalars.return_type() = gen_pointer_type(char_type());
  for (const typet &t : std::vector<typet>{
         gen_pointer_type(char_type()),
         int_type(),
         long_long_int_type(),
         signedbv_typet(64),
         size_type()})
    scalars.arguments().emplace_back(t);
  const type2tc char_ptr = pointer_type2tc(char_type2());
  same(
    function_type2(
      char_ptr,
      {char_ptr,
       int_type2(),
       long_long_int_type2(),
       get_int64_type(),
       size_type2()}),
    scalars);

  code_typet returns_bool;
  returns_bool.return_type() = bool_type();
  same(function_type2(get_bool_type()), returns_bool);
}

TEST_CASE(
  "build_member2 gives the member that build_member migrates to",
  "[python-frontend][irep2][member]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  const namespacet ns(context);
  const namespacet *const saved = migrate_namespace_lookup;
  migrate_namespace_lookup = &ns;

  struct_typet pair;
  pair.tag("pair");
  pair.components().emplace_back("element_0", long_long_int_type());
  pair.components().emplace_back(
    "element_1", array_typet(char_type(), from_integer(3, size_type())));
  pair.components().emplace_back("type_id", size_type());

  symbolt pair_sym;
  symbolt ref_sym;
  pair_sym.id = pair_sym.name = "p";
  pair_sym.set_type(pair);
  ref_sym.id = ref_sym.name = "r";
  ref_sym.set_type(pointer_typet(pair));
  context.add(pair_sym);
  context.add(ref_sym);
  const exprt base = python_expr::build_symbol(*context.find_symbol("p"));
  const exprt ref = python_expr::build_symbol(*context.find_symbol("r"));

  REQUIRE(is_nil_expr(python_expr::build_member2(ref, "type_id", size_type())));
  REQUIRE(
    python_expr::build_member(ref, "type_id", size_type()) ==
    member_exprt(ref, "type_id", size_type()));

  for (const auto &c : pair.components())
  {
    const irep_idt &name = c.get_name();
    expr2tc member;
    expr2tc deref_member;
    migrate_expr(python_expr::build_member(base, name, c.type()), member);
    migrate_expr(
      python_expr::build_deref_member(ref, name, c.type()), deref_member);

    const expr2tc member2 = python_expr::build_member2(base, name, c.type());
    REQUIRE(to_member2t(member2).member == name);
    REQUIRE(member2 == member);

    const expr2tc deref_member2 =
      python_expr::build_deref_member2(ref, name, migrate_type(c.type()));
    REQUIRE(is_dereference2t(to_member2t(deref_member2).source_value));
    REQUIRE(deref_member2 == deref_member);
  }

  migrate_namespace_lookup = saved;
}

TEST_CASE(
  "get_tuple_element2 gives what get_tuple_element migrates to",
  "[python-frontend][irep2][tuple]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  nlohmann::json ast = nlohmann::json::object();
  contextt context;
  global_scope gs;
  python_converter converter(context, &ast, gs);
  const namespacet *const saved = migrate_namespace_lookup;
  migrate_namespace_lookup = &converter.name_space();

  tuple_handler &tuples = converter.get_tuple_handler();
  const std::vector<typet> types = {
    long_long_int_type(), double_type(), pointer_typet(char_type())};
  const struct_typet type = tuples.create_tuple_struct_type(types);
  struct_exprt literal(type);
  for (const typet &t : types)
    literal.copy_to_operands(symbol_exprt("e", t));

  for (const exprt &tuple : {exprt(symbol_exprt("t", type)), exprt(literal)})
    for (size_t i = 0; i < types.size(); i++)
    {
      const expr2tc built = tuples.get_tuple_element2(tuple, type, i);
      REQUIRE(is_symbol2t(built) == (tuple.id() == "struct"));
      REQUIRE(built == migrate_expr(tuples.get_tuple_element(tuple, type, i)));
    }

  migrate_namespace_lookup = saved;
}

TEST_CASE(
  "untyped_str_type2 gives the type of a str of unknown length",
  "[python-frontend][irep2][str-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  nlohmann::json ast = nlohmann::json::object();
  contextt context;
  global_scope gs;
  python_converter converter(context, &ast, gs);

  const type2tc migrated =
    migrate_type(converter.get_type_handler().get_typet("str", 0));
  REQUIRE(untyped_str_type2() == migrated);
  REQUIRE(full_eq(
    migrate_type_back(untyped_str_type2()), migrate_type_back(migrated)));
}

TEST_CASE(
  "the subtype of a char migrates to the empty type",
  "[python-frontend][irep2][str-type]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  REQUIRE(migrate_type(char_type().subtype()) == get_empty_type());
}

TEST_CASE(
  "build_typecast2 gives the cast that build_typecast migrates to",
  "[python-frontend][irep2][typecast]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  const namespacet ns(context);
  const namespacet *const saved = migrate_namespace_lookup;
  migrate_namespace_lookup = &ns;

  const std::vector<exprt> operands = {
    from_integer(-1, int_type()),
    symbol_exprt("i", long_long_int_type()),
    symbol_exprt("n", size_type()),
    symbol_exprt("b", bool_type()),
    symbol_exprt("d", double_type())};
  const std::vector<std::pair<typet, type2tc>> types = {
    {signed_size_type(), signed_size_type2()},
    {signedbv_typet(64), get_int64_type()},
    {double_type(), double_type2()}};

  for (const exprt &from : operands)
    for (const auto &[legacy, native] : types)
    {
      expr2tc migrated;
      migrate_expr(python_expr::build_typecast(from, legacy), migrated);
      const expr2tc built = python_expr::build_typecast2(from, native);
      REQUIRE(built == migrated);
      REQUIRE(full_eq(migrate_expr_back(built), migrate_expr_back(migrated)));
    }

  migrate_namespace_lookup = saved;
}

TEST_CASE(
  "the IREP2 call and dereference builders give what the legacy ones migrate "
  "to",
  "[python-frontend][irep2][call]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  contextt context;
  const namespacet ns(context);
  const namespacet *const saved = migrate_namespace_lookup;
  migrate_namespace_lookup = &ns;

  const pointer_typet void_ptr{empty_typet()};
  code_typet fn_type;
  fn_type.return_type() = bool_type();
  fn_type.arguments().emplace_back(void_ptr);
  fn_type.arguments().emplace_back(size_type());

  symbolt fn;
  symbolt ptr;
  fn.id = fn.name = "f";
  fn.set_type(fn_type);
  ptr.id = ptr.name = "p";
  ptr.set_type(pointer_typet(void_ptr));
  context.add(fn);
  context.add(ptr);
  const symbolt &callee = *context.find_symbol("f");
  const exprt ref = python_expr::build_symbol(*context.find_symbol("p"));
  const auto migrated = [](const exprt &e) {
    expr2tc result;
    migrate_expr(e, result);
    return result;
  };
  // full_eq also compares the attributes that operator== ignores.
  const auto same = [](const expr2tc &a, const expr2tc &b) {
    return a == b && full_eq(migrate_expr_back(a), migrate_expr_back(b));
  };

  const expr2tc deref =
    python_expr::build_dereference2(ref, pointer_type2tc(get_empty_type()));
  REQUIRE(is_dereference2t(deref));
  REQUIRE(same(deref, migrated(python_expr::build_dereference(ref, void_ptr))));

  const std::vector<exprt> args = {
    migrate_expr_back(deref), from_integer(3, size_type())};
  const expr2tc by_symbol =
    python_expr::build_call_expr2(callee, get_bool_type(), args);
  REQUIRE(to_sideeffect2t(by_symbol).arguments.size() == 2);
  REQUIRE(same(
    by_symbol,
    migrated(python_expr::build_call_expr(callee, bool_type(), args))));

  const exprt callee_expr = python_expr::build_symbol(callee);
  const expr2tc by_expr =
    python_expr::build_call2(callee_expr, get_bool_type(), args);
  REQUIRE(by_expr == by_symbol);
  REQUIRE(same(
    by_expr,
    migrated(python_expr::build_call(callee_expr, bool_type(), args))));

  migrate_namespace_lookup = saved;
}

TEST_CASE(
  "build_struct gives the migrated form of a legacy struct",
  "[python-frontend][irep2][struct]")
{
  cmdlinet cmdline;
  REQUIRE_FALSE(config.set(cmdline));

  struct_typet pair;
  pair.tag("tag-tuple_pair");
  pair.components().emplace_back("element_0", "element_0", double_type());
  pair.components().emplace_back("element_1", "element_1", size_type());
  const std::vector<exprt> members = {
    from_double(1.5, double_type()), from_integer(3, size_type())};

  exprt legacy("struct", pair);
  legacy.copy_to_operands(members[0], members[1]);
  expr2tc migrated;
  migrate_expr(legacy, migrated);

  const exprt built = python_expr::build_struct(pair, members);
  REQUIRE(built.id() == "struct");
  REQUIRE(built.operands().size() == 2);
  REQUIRE(full_eq(built, migrate_expr_back(migrated)));
}

TEST_CASE(
  "build_and and build_or nest their operands to the left",
  "[python-frontend][irep2][bool]")
{
  contextt context;
  const namespacet ns(context);
  const namespacet *const saved = migrate_namespace_lookup;
  migrate_namespace_lookup = &ns;

  const exprt a = symbol_exprt("a", bool_type());
  const exprt b = symbol_exprt("b", bool_type());
  const exprt c = symbol_exprt("c", bool_type());

  REQUIRE(full_eq(
    python_expr::build_and({a, b, c}),
    python_expr::build_and(python_expr::build_and(a, b), c)));
  REQUIRE(full_eq(
    python_expr::build_or({a, b, c}),
    python_expr::build_or(python_expr::build_or(a, b), c)));

  const std::vector<exprt> one = {a};
  REQUIRE(python_expr::build_and(one).id() == "symbol");
  REQUIRE(python_expr::build_or(one).id() == "symbol");

  migrate_namespace_lookup = saved;
}
