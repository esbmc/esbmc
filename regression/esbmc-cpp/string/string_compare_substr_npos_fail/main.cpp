#include <cassert>
#include <string>

int main()
{
  std::string s("abc"), t("xbc");
  assert(s.compare(1, std::string::npos, t, 1) != 0);
}
