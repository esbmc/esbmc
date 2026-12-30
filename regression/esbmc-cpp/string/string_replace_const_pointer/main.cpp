#include <cassert>
#include <string>

int main()
{
  const char *p = "xyz";
  std::string a("abc");
  a.replace(a.begin() + 1, a.end(), p);
  assert(a == "axyz");
  a.replace(a.begin() + 2, a.end(), p, 1);
  assert(a == "axx");
}
