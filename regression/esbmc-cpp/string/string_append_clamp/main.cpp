#include <cassert>
#include <string>

int main()
{
  std::string x("xyz");

  std::string a("abc");
  a.append(x, 1, std::string::npos);
  assert(a == "abcyz");

  std::string b("abc");
  b.append(x, 2, 5);
  assert(b == "abcz");

  std::string c("abc");
  c.append(x, 3, 1).append(x, 0, 0);
  assert(c == "abc");

  std::string d("abc");
  d.append(d, 1, std::string::npos);
  assert(d == "abcbc");

  std::string e("abc");
  std::string n(3, '\0');
  e.append(n, 1, 2);
  assert(e.length() == 5);
  assert(e[3] == '\0');
}
