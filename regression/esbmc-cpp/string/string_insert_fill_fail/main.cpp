#include <cassert>
#include <string>

int main()
{
  std::string s("xy");
  s.insert(1, 3, 'c');
  assert(s[4] == 'c');
}
