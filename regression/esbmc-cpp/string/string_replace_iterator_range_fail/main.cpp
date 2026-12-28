#include <cassert>
#include <string>

int main()
{
  std::string x("xyz");
  std::string a("abc");
  a.replace(a.begin() + 1, a.begin() + 2, x.begin() + 1, x.end());
  assert(a.length() == 3);
}
