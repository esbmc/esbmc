#include <cassert>
#include <string>

int main()
{
  std::string x("wxyz");
  std::string a("ab");
  a.insert(a.begin() + 1, x.begin() + 1, x.begin() + 3);
  assert(a.length() == 5);
}
