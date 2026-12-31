#include <cassert>
#include <string>

int main()
{
  std::string x("wxyz");
  std::string a("ab");
  std::string::iterator i = a.insert(a.begin() + 1, x.begin(), x.end());
  assert(a == "awxyzb" && *i == 'w');

  std::string b("ab");
  b.insert(b.begin() + 1, x.begin() + 1, x.begin() + 3);
  assert(b == "axyb");
  b.insert(b.begin(), x.begin(), x.begin());
  assert(b == "axyb");

  const char p[] = "xyz";
  std::string c("ab");
  c.insert(c.end(), p, p + 2);
  assert(c == "abxy");

  std::string d("ab");
  d.insert(d.begin() + 1, d.begin(), d.end());
  assert(d == "aabb");
}
