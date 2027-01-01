#include <cassert>
#include <string>

int main()
{
  const char p[] = "xyz";
  std::string a("ab");
  a.insert(a.begin() + 1, p, p + 2);
  assert(a == "ab");
}
