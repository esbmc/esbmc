#define CATCH_CONFIG_MAIN
#include <catch2/catch.hpp>
#include <util/irep/irep_input.h>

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
  REQUIRE_THROWS_AS(in.peek(), std::runtime_error);
  REQUIRE_THROWS_AS(in.get(), std::runtime_error);
}

TEST_CASE(
  "IRep input rejects incomplete reads without advancing",
  "[irep_input]")
{
  const char data[] = {'a', 'b', 'c'};
  irep_inputt in(data);
  REQUIRE(in.read(0).empty());
  REQUIRE_THROWS_AS(in.read(4), std::runtime_error);
  const auto prefix = in.read(2);
  REQUIRE(prefix.size() == 2);
  REQUIRE(prefix[0] == 'a');
  REQUIRE(prefix[1] == 'b');
  REQUIRE(in.get() == 'c');
  REQUIRE(in.read(0).empty());
  REQUIRE_THROWS_AS(in.read(1), std::runtime_error);
}
