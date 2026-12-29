#include <cassert>
#include <string>

int main()
{
  std::string a("abc");
  char b[] = "xyz";
  a.replace(a.begin(), a.end(), b, b + 3);
  assert(a == "xyz");
}
