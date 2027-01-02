#include <cassert>
#include <string>

int main()
{
  std::string s("yz");
  s.insert(1, "x", 1);
  assert(s[1] == 'x');
  s.insert(1, "ab", 2);
  assert(s.size() == 3);
  return 0;
}
