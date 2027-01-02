#include <cassert>
#include <string>

int main()
{
  std::string t("abc");
  t.insert(1, t);
  assert(t[2] != 'b');
}
