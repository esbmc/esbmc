#include <cassert>
#include <string>

int main()
{
  using namespace std::string_literals;
  auto s = "abc"s;
  s += "d"s;
  assert(s == "abcd" && ("a"s + "b") == "ab");
  assert("a\0b"s.size() == 3);

  using namespace std::literals;
  assert(""s.empty());
}
