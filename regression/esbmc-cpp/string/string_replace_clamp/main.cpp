#include <cassert>
#include <string>

int main()
{
  std::string x("xyz");

  std::string a("abc");
  a.replace(1, 9, x);
  assert(a == "axyz");

  std::string b("abc");
  b.replace(3, 1, "xy");
  assert(b == "abcxy");

  std::string c("abc");
  c.replace(1, 1, x, 1, std::string::npos);
  assert(c == "ayzc");

  std::string d("abc");
  d.replace(1, 1, x, 3, 1);
  assert(d == "ac");

  std::string e("abc");
  e.replace(1, 1, "xyz", 0);
  assert(e == "ac");

  std::string f("abc");
  size_t none = 0;
  f.replace(1, 9, none, 'x');
  assert(f == "a");
}
