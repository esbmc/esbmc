#include <cassert>
#include <string>

int main()
{
  std::string x("x\0y", 3);
  std::string t("abc");
  t.replace(1, 1, x);
  assert(t.length() == 5);
  assert(t[3] == 'y');
}
