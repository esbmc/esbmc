#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>

#include <rust-frontend/rust_mir_file.h>

#include <stdexcept>

namespace
{
// Writes what driver.rs does: little-endian 64-bit numbers.
struct writert
{
  std::string bytes = "ESBMCMIR";

  writert &number(uint64_t value)
  {
    for (int i = 0; i < 8; ++i)
      bytes += static_cast<char>(value >> (8 * i));
    return *this;
  }
  writert &numbers(std::initializer_list<uint64_t> values)
  {
    for (uint64_t value : values)
      number(value);
    return *this;
  }
  writert &text(const std::string &value)
  {
    number(value.size());
    bytes += value;
    return *this;
  }
};

constexpr uint64_t u8 = 2;
constexpr uint64_t field = 0;
constexpr uint64_t subslice = 6;

// One function `f` with one local and one block that returns, and one type.
std::string program(uint64_t is_local = 1)
{
  writert out;
  out.number(1).text("f").number(3);
  out.number(1).number(7).text("x").numbers({2, 1});
  out.number(1);
  // One statement: op and line, then dst with two projections.
  out.number(1).numbers({2, 40});
  out.numbers({u8, is_local, 5, 2, field, 9, 0, 0, subslice, 6, 7, 8, 11});
  out.number(UINT64_MAX);
  out.numbers({u8, 0, 21, 0, 0}).numbers({u8, 0, 22, 0, 0});
  out.number(0).number(13);
  // The terminator.
  out.numbers({14, 41}).numbers({u8, 0, 45, 0, 46});
  out.numbers({50, 51, 1}).numbers({u8, 0, 55, 0, 56}).text("m");
  out.number(1).numbers({60, 61, 62});
  out.number(1).numbers({u8, 0, 70, 0, 0}).number(80);
  // One frozen place.
  out.number(1).numbers({u8, 1, 81, 0, 0});
  // The type.
  out.number(1).numbers({12, 90}).text("S").numbers({1, 0});
  out.number(1).text("a").number(91);
  out.numbers({1, 92}).numbers({1, 93}).numbers({94, 95});
  out.numbers({1, 96})
    .numbers({1, 103})
    .numbers({1, 104})
    .numbers({1, 97})
    .numbers({1, 2, 98, 99, 100, 101});
  out.numbers({102, 1});
  // Whether the crate has unsafe code.
  out.number(1);
  return out.bytes;
}
} // namespace

TEST_CASE("Every field of a program is read back", "[rust]")
{
  const rust_mir_filet file(program());
  REQUIRE(file.mir.functions.size == 1);
  const rust_functiont &f = file.mir.functions.data[0];
  CHECK(std::string(f.name.data, f.name.size) == "f");
  CHECK(f.arg_count == 3);

  REQUIRE(f.locals.size == 1);
  CHECK(f.locals.data[0].type == 7);
  CHECK(std::string(f.locals.data[0].name.data, 1) == "x");
  CHECK(f.locals.data[0].is_static == 2);
  CHECK(f.locals.data[0].read_only == 1);

  REQUIRE(f.blocks.size == 1);
  REQUIRE(f.blocks.data[0].statements.size == 1);
  const rust_statementt &s = f.blocks.data[0].statements.data[0];
  CHECK(s.op == rust_opt::add);
  CHECK(s.line == 40);
  CHECK(s.dst.type == rust_typet::u8);
  CHECK(s.dst.is_local == 1);
  CHECK(s.dst.value == 5);
  REQUIRE(s.dst.projection.size == 2);
  CHECK(s.dst.projection.data[0].kind == rust_projection_kindt::field);
  CHECK(s.dst.projection.data[0].value == 9);
  CHECK(s.dst.projection.data[1].kind == rust_projection_kindt::subslice);
  CHECK(s.dst.projection.data[1].value == 6);
  CHECK(s.dst.projection.data[1].to == 7);
  CHECK(s.dst.projection.data[1].type == 8);
  CHECK(s.dst.high == 11);
  CHECK(s.overflow == SIZE_MAX);
  CHECK(s.lhs.value == 21);
  CHECK(s.rhs.value == 22);
  CHECK(s.operands.size == 0);
  CHECK(s.variant == 13);

  const rust_terminatort &t = f.blocks.data[0].terminator;
  CHECK(t.op == rust_opt::return_);
  CHECK(t.line == 41);
  CHECK(t.dst.value == 45);
  CHECK(t.dst.high == 46);
  CHECK(t.target == 50);
  CHECK(t.otherwise == 51);
  CHECK(t.expected == 1);
  CHECK(t.arg.value == 55);
  CHECK(t.arg.high == 56);
  CHECK(std::string(t.message.data, t.message.size) == "m");
  REQUIRE(t.targets.size == 1);
  CHECK(t.targets.data[0].value == 60);
  CHECK(t.targets.data[0].target == 61);
  CHECK(t.targets.data[0].high == 62);
  REQUIRE(t.args.size == 1);
  CHECK(t.args.data[0].value == 70);
  CHECK(t.callee == 80);

  REQUIRE(f.frozen.size == 1);
  CHECK(f.frozen.data[0].is_local == 1);
  CHECK(f.frozen.data[0].value == 81);

  REQUIRE(file.mir.types.size == 1);
  const rust_type_infot &type = file.mir.types.data[0];
  CHECK(type.kind == rust_typet::struct_);
  CHECK(type.pointee == 90);
  CHECK(std::string(type.name.data, type.name.size) == "S");
  REQUIRE(type.fields.size == 1);
  CHECK(type.fields.data[0] == 0);
  REQUIRE(type.field_names.size == 1);
  CHECK(std::string(type.field_names.data[0].data, 1) == "a");
  CHECK(type.length == 91);
  CHECK(type.discriminants.data[0] == 92);
  CHECK(type.offsets.data[0] == 93);
  CHECK(type.align == 94);
  CHECK(type.untagged == 95);
  CHECK(type.niche_values.data[0] == 96);
  CHECK(type.absent.data[0] == 103);
  CHECK(type.uninhabited.data[0] == 104);
  CHECK(type.niche_path.data[0] == 97);
  REQUIRE(type.validity.size == 1);
  CHECK(type.validity.data[0].kind == rust_validity_kindt::range);
  CHECK(type.validity.data[0].start == 98);
  CHECK(type.validity.data[0].start_high == 99);
  CHECK(type.validity.data[0].end == 100);
  CHECK(type.validity.data[0].end_high == 101);
  CHECK(type.size == 102);
  CHECK(type.is_bucket == 1);
  CHECK(file.mir.is_unsafe == 1);
}

TEST_CASE("Malformed driver output is rejected", "[rust]")
{
  const std::string good = program();
  const auto rejects = [](const std::string &bytes) {
    CHECK_THROWS_AS(rust_mir_filet(bytes), std::runtime_error);
  };

  SECTION("every truncation")
  {
    for (size_t size = 0; size < good.size(); ++size)
      rejects(good.substr(0, size));
  }
  SECTION("trailing bytes")
  {
    rejects(good + '\0');
  }
  SECTION("another file format")
  {
    rejects("x" + good.substr(1));
  }
  SECTION("a length beyond the end of the file")
  {
    rejects(writert().number(UINT64_MAX).bytes);
    rejects(writert().number(1).number(UINT64_MAX).bytes);
  }
  SECTION("a number too large for its field")
  {
    rejects(program(uint64_t(1) << 32));
  }
}
