#include <cassert>
#include <string>

int main()
{
  std::string x("xyz");

  std::string a("abc");
  a.replace(a.begin() + 1, a.begin() + 2, x.begin() + 1, x.end());
  assert(a == "ayzc");

  std::string b("abc");
  b.replace(b.begin(), b.end(), x.begin(), x.begin() + 1);
  assert(b == "x");

  std::string c("abc");
  c.replace(c.begin() + 1, c.end(), x.end(), x.end());
  assert(c == "a");

  std::string d("abc");
  d.replace(d.end(), d.end(), x.begin(), x.end());
  assert(d == "abcxyz");

  std::string e("abc");
  e.replace(e.begin(), e.begin() + 1, e.begin() + 1, e.end());
  assert(e == "bcbc");
}
