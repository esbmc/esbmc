// Range assign needs the source buffer pointer even after iterator arithmetic.
#include <string>
#include <cassert>

int main()
{
  std::string a;
  a.append(5, '*');
  assert(a == "*****");

  std::string b;
  std::string src = "hello world";
  b.append(src.begin() + 6, src.end());
  assert(b == "world");

  // Range assign from (begin()+k, end()-k): exercises both endpoints
  // moving away from the trivial begin()/end() positions.
  std::string c;
  c.assign(src.begin() + 6, src.end() - 1);
  assert(c == "worl");

  return 0;
}
