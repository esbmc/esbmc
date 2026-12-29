#include <cassert>
#include <string>

int main()
{
  std::string s("abc"), t("bc");
  assert(s.compare(1, std::string::npos, t) != 0);
}
