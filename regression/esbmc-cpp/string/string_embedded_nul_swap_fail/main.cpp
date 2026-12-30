#include <cassert>
#include <string>

int main()
{
  std::string a("a\0b", 3);
  std::string b("wxyz");
  a.swap(b);
  assert(b[2] != 'b');
}
