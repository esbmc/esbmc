#include <cassert>
#include <string>

int main()
{
  std::string a("abcd");
  const char *p = "xyz";
  a.replace(a.begin() + 1, a.begin() + 3, p, p + 3);
  assert(a == "abcd");
}
