#include <cassert>
#include <string>

int main()
{
  std::string t("abc");
  std::string i("xy");
  i.insert(1, t, 1, std::string::npos);
  assert(i.length() == 1);
}
