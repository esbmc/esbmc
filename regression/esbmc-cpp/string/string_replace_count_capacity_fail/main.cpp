#include <cassert>
#include <string>

int main()
{
  std::string t("abc");
  std::string x(100, 'x');
  t.replace(1, 1, x.c_str(), 128);
}
