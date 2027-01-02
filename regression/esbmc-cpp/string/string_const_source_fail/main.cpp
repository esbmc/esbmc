#include <cassert>
#include <string>

int main()
{
  const std::string x("xy");
  std::string a("abc");
  a.insert(1, x);
  assert(a == "abcxy");
}
