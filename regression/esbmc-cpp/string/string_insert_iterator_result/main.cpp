#include <cassert>
#include <string>

int main()
{
  std::string a("ab");
  std::string::iterator i = a.insert(a.end(), 'c');
  assert(a == "abc" && *i == 'c');
  i = a.insert(a.begin() + 1, 2, 'x');
  assert(a == "axxbc" && *i == 'x' && i == a.begin() + 1);
  a.insert(a.begin(), 2, 121);
  assert(a == "yyaxxbc");
}
