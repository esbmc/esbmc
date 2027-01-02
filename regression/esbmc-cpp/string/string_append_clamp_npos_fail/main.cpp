#include <cassert>
#include <string>

int main()
{
  std::string x("xyz");
  std::string a("abc");
  a.append(x, 1, std::string::npos);
  assert(a.length() == 6);
}
