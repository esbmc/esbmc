#include <cassert>
#include <string>

int main()
{
  const std::string x("wxyz");
  std::string a("ab");
  a.append(x, 2);
  assert(a == "abyz");
  a.assign(x, 1);
  assert(a == "xyz");
  a.insert(1, x, 3);
  assert(a == "xzyz");
  a.replace(0, 3, x, 2);
  assert(a == "yzz");
}
