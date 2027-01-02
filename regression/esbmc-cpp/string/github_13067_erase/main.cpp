#include <cassert>
#include <string>
int main()
{
  std::string s("abc");
  s.erase(s.begin());
  std::string::iterator it = s.begin();
  assert(*it == 'b' && s.size() == 2);
  return 0;
}
