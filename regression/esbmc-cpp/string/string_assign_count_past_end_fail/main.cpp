#include <string>

int main()
{
  std::string s("yz");
  std::string t("abc");
  s.assign(t.c_str(), 5);
  return 0;
}
