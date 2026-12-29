#include <cassert>
#include <string>

int main()
{
  const char *p = "xyz";
  std::string a("abc");
  a.replace(a.begin() + 1, a.end(), p, 2);
  assert(a.length() == 4);
}
