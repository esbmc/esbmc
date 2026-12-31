#include <cassert>
#include <string>

int main()
{
  std::string x("xyz");
  std::string t("abc");
  t.replace(1, 1, x, 1, std::string::npos);
  assert(t.length() == 2);
}
