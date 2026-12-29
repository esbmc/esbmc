#include <cassert>
#include <optional>
#include <string>

int main()
{
  std::optional<std::string> s = "ab";
  assert(*s == "ab");
  s = "c";
  assert(s->size() == 1);
  std::optional<std::string> m = std::make_optional<std::string>(2, 'x');
  assert(*m == "xx");
  std::optional<std::string> n(std::in_place, 1, 'y');
  assert(*n == "y");
}
