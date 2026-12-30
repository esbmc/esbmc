#include <cassert>
#include <string>

int main()
{
  std::string a("ab");
  a.append(2, '\0');
  assert(a.length() == 2);
}
