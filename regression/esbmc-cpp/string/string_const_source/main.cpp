#include <cassert>
#include <string>

int main()
{
  const std::string x("xy");

  std::string a("abc");
  a.insert(1, x);
  assert(a == "axybc");
  a.insert(0, x, 1, 1);
  assert(a == "yaxybc");
  a.insert(6, std::string("d"));
  assert(a == "yaxybcd");

  std::string b("abc");
  b.append(x).append(x, 1, 1);
  assert(b == "abcxyy");

  std::string c("abc");
  c.assign(x);
  assert(c == "xy");
  c.assign(x, 1, 1);
  assert(c == "y");

  std::string d("abc");
  d.replace(0, 1, x, 1, 1);
  assert(d == "ybc");
  d.replace(d.begin(), d.end(), x);
  assert(d == "xy");
}
