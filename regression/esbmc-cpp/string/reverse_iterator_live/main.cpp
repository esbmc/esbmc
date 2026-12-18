#include <string>
#include <cassert>

int main()
{
  std::string s("abc");
  std::string r;
  for (std::string::reverse_iterator it = s.rbegin(); it != s.rend(); ++it)
    r += *it;
  assert(r == "cba");
  assert(*s.rbegin() == 'c');
  assert(*(s.rend() - 1) == 'a');
  std::string e;
  assert(e.rbegin() == e.rend());
  return 0;
}
