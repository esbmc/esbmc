#include <cassert>
#include <string>

int main()
{
  std::string a("a\0b", 3);
  std::string b("wxyz");
  a.swap(b);
  assert(a == "wxyz");
  assert(b.size() == 3);
  assert(b[1] == '\0');
  assert(b[2] == 'b');

  b.swap(b);
  assert(b.size() == 3);
  assert(b[2] == 'b');
}
