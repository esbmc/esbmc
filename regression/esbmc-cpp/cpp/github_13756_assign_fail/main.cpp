#include <cassert>
#include <string>

int main()
{
  std::string s("abcdef");
  s.assign(s.c_str() + 1, 3);
  assert(s[0] == 'a' && s[2] == 'd' && s.length() == 3);
}
