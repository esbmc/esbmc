#include <cassert>
#include <string>

int main()
{
  std::string a("abc");
  a.replace(1, 1, a);
  assert(a == "aabcc");

  std::string b("abc");
  b.replace(0, 1, b, 1, 2);
  assert(b == "bcbc");

  std::string c("abc");
  c.replace(0, 2, c.c_str() + 1, 2);
  assert(c == "bcc");

  std::string d("abc");
  d.replace(0, 1, d.c_str());
  assert(d == "abcbc");

  std::string e("abc");
  e.replace(e.begin(), e.begin() + 1, e);
  assert(e == "abcbc");
}
