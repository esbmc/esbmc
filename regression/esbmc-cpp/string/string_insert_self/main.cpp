#include <cassert>
#include <string>

int main()
{
  std::string a("abc");
  a.insert(1, a);
  assert(a == "aabcbc");
  assert(a.length() == 6);

  std::string b("abc");
  b.insert(1, b.c_str() + 1);
  assert(b == "abcbc");

  std::string c("abc");
  c.insert(1, c.c_str(), 2);
  assert(c == "aabbc");
}
