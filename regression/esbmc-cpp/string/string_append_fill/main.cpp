#include <cassert>
#include <string>

int main()
{
  std::string a("ab");
  a.append(0, 'x');
  assert(a == "ab");
  a.append(2, '\0');
  assert(a.length() == 4 && a[2] == '\0' && a[3] == '\0');
  a.append(1, 'c');
  assert(a.length() == 5 && a[4] == 'c');
}
