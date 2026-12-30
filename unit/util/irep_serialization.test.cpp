#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <sstream>
#include <util/irep/irep_input.h>
#include <util/irep/irep_serialization.h>

namespace
{
irept round_trip(const irept &src)
{
  irep_serializationt::ireps_containert write_container;
  irep_serializationt writer(write_container);
  std::ostringstream out;
  writer.reference_convert(src, out);

  irep_serializationt::ireps_containert read_container;
  irep_serializationt reader(read_container);
  const auto bytes = out.str();
  irep_inputt in(bytes);
  irept dst;
  reader.reference_convert(in, dst);
  return dst;
}
} // namespace

SCENARIO(
  "goto-binary ireps survive a write/read round trip",
  "[core][utils][irep_serialization]")
{
  GIVEN("a tree whose children are numbered after their parent")
  {
    irept root("root");
    root.get_sub().push_back(irept("first_child"));
    root.get_sub().push_back(irept("second_child"));

    THEN("every child reads back in its own position")
    {
      irept out = round_trip(root);
      REQUIRE(full_eq(out, root));
      REQUIRE(out.get_sub().size() == 2);
      REQUIRE(out.get_sub()[0].id() == "first_child");
      REQUIRE(out.get_sub()[1].id() == "second_child");
    }
  }

  GIVEN("a subtree that occurs twice under one parent")
  {
    irept shared("shared");
    shared.get_sub().push_back(irept("leaf"));

    irept root("root");
    root.get_sub().push_back(shared);
    root.get_sub().push_back(irept("between"));
    root.get_sub().push_back(shared);

    THEN("the back reference resolves to the first occurrence")
    {
      irept out = round_trip(root);
      REQUIRE(full_eq(out, root));
      REQUIRE(out.get_sub().size() == 3);
      REQUIRE(full_eq(out.get_sub()[0], out.get_sub()[2]));
      REQUIRE(out.get_sub()[0].get_sub()[0].id() == "leaf");
      REQUIRE(out.get_sub()[1].id() == "between");
    }
  }

  GIVEN("named subs and comments alongside subs")
  {
    irept root("root");
    root.get_sub().push_back(irept("positional"));
    root.add("named").id("named_value");

    THEN("each slot reads back with its own content")
    {
      irept out = round_trip(root);
      REQUIRE(full_eq(out, root));
      REQUIRE(out.get_sub()[0].id() == "positional");
      REQUIRE(out.find("named").id() == "named_value");
    }
  }
}

SCENARIO(
  "a truncated string is reported, not silently completed",
  "[core][utils][irep_serialization]")
{
  irep_serializationt::ireps_containert container;
  irep_serializationt reader(container);

  GIVEN("a stream that ends where an escape sequence began")
  {
    irep_inputt in({"ab\\", 3});

    THEN("the escaped character is not invented")
    {
      REQUIRE(reader.read_string(in).as_string() == "ab");
    }
  }

  GIVEN("a stream that ends without the string's terminator")
  {
    irep_inputt in({"ab", 2});

    THEN("what was read is returned")
    {
      REQUIRE(reader.read_string(in).as_string() == "ab");
    }
  }

  GIVEN("a complete escaped string")
  {
    std::ostringstream out;
    write_string(out, std::string("a\\b"));
    const auto bytes = out.str();
    irep_inputt in(bytes);

    THEN("the escape reads back as the character it protected")
    {
      REQUIRE(reader.read_string(in).as_string() == "a\\b");
    }
  }
}

TEST_CASE("GOTO words require four bytes", "[core][utils][irep_serialization]")
{
  const char bytes[] = {'\xff', '\0', '\x12', '\x34'};
  for (size_t size = 0; size < sizeof(bytes); ++size)
  {
    irep_inputt in({bytes, size});
    REQUIRE_THROWS_AS(irep_serializationt::read_long(in), std::string);
  }

  irep_inputt in(bytes);
  REQUIRE(irep_serializationt::read_long(in) == 0xff001234u);
  REQUIRE(in.empty());
}

TEST_CASE(
  "IRep input preserves byte values and cursor position",
  "[irep_input]")
{
  const char data[] = {'\xff', '\0', 'x'};
  irep_inputt in(data);
  REQUIRE_FALSE(in.empty());
  REQUIRE(in.peek() == 255);
  REQUIRE(in.peek() == 255);
  REQUIRE(in.get() == 255);
  REQUIRE(in.get() == 0);
  REQUIRE(in.peek() == 'x');
  REQUIRE(in.get() == 'x');
  REQUIRE(in.empty());
  REQUIRE_THROWS_AS(in.peek(), std::string);
  REQUIRE_THROWS_AS(in.get(), std::string);
}

TEST_CASE(
  "IRep input rejects incomplete reads without advancing",
  "[irep_input]")
{
  const char data[] = {'a', 'b', 'c'};
  irep_inputt in(data);
  REQUIRE(in.read(0).empty());
  REQUIRE_THROWS_AS(in.read(4), std::string);
  const auto prefix = in.read(2);
  REQUIRE(prefix.size() == 2);
  REQUIRE(prefix[0] == 'a');
  REQUIRE(prefix[1] == 'b');
  REQUIRE(in.get() == 'c');
  REQUIRE(in.read(0).empty());
  REQUIRE_THROWS_AS(in.read(1), std::string);
}

TEST_CASE("GOTO words can start at an unaligned offset", "[irep_serialization]")
{
  alignas(4) const char data[] = {'a', '\x01', '\x02', '\x03', '\x04', 'b'};
  irep_inputt in(data);
  REQUIRE(in.get() == 'a');
  REQUIRE(irep_serializationt::read_long(in) == 0x01020304u);
  REQUIRE(in.get() == 'b');
  REQUIRE(in.empty());
}
