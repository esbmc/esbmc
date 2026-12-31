#include <cassert>
#include <string>

int main()
{
  const std::string x("wxyz");
  std::string a("ab");
  a.append(x, 2);
  assert(a.length() == 3);
}
