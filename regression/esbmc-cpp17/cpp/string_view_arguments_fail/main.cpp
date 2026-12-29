#include <cassert>
#include <string>
#include <string_view>

int main()
{
  std::string_view word = "xlox", v = word.substr(1, 2);
  std::string a;
  a = v;
  assert(a == "lox");
}
