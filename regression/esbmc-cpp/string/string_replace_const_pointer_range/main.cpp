#include <cassert>
#include <string>

int main()
{
  std::string a("abcd");
  const char *p = "xyz";
  a.replace(a.begin() + 1, a.begin() + 3, p, p + 3);
  assert(a == "axyzd");
  a.replace(a.begin(), a.begin() + 4, p, p);
  assert(a == "d");
  // Two integers are the count-and-character form.
  a.replace(a.begin(), a.end(), 2, 99);
  assert(a == "cc");
}
