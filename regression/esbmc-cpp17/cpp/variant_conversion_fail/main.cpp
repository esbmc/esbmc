#include <cassert>
#include <string>
#include <variant>

int main()
{
  std::variant<std::string, bool> v = "abc";
  assert(v.index() == 1);
}
