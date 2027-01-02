#include <cassert>
#include <string>

int main()
{
  std::string a("abc");
  std::string x("xyz");
  a.replace(a.begin(), a.end(), x.begin(), x.end() + 2);
}
