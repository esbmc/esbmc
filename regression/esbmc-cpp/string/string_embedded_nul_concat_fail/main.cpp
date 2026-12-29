#include <cassert>
#include <string>

int main()
{
  const std::string t("a\0b", 3);
  std::string s("x");
  s += t;
  assert(s[3] != 'b');
}
