#include <cassert>
#include <string>

int main()
{
  std::string t("abc");
  t.replace(0, 1, t);
  assert(t.length() != 5);
}
