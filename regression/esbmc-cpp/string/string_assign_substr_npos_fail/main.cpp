#include <cassert>
#include <string>

int main()
{
  std::string t("abc");
  std::string a;
  a.assign(t, 1, std::string::npos);
  assert(a.length() != 2);
}
