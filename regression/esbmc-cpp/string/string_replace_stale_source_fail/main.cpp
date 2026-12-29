#include <cassert>
#include <string>

int main()
{
  std::string a("abc");
  std::string x("xyz");
  std::string::iterator first = x.begin();
  x.erase(1, 1);
  a.replace(a.begin(), a.end(), first, x.end());
}
