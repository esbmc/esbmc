#include <cassert>
#include <string>

int main()
{
  std::string t("abcd");
  t[1] = '\0';
  std::string a;
  a.assign(t, 0, 4);
  assert(a[2] != 'c');
}
