#include <cassert>
#include <string>

int main()
{
  const std::string t("a\0b", 3);

  std::string s("x");
  s += t;
  assert(s.size() == 4);
  assert(s[2] == '\0');
  assert(s[3] == 'b');

  std::string p(t);
  p += "cd";
  assert(p.size() == 5);
  assert(p[2] == 'b');
  assert(p[4] == 'd');

  std::string c(t);
  c += 'e';
  assert(c.size() == 4);
  assert(c[2] == 'b');
  assert(c[3] == 'e');

  std::string twice(t);
  twice += twice;
  assert(twice.size() == 6);
  assert(twice[2] == 'b');
  assert(twice[5] == 'b');
}
