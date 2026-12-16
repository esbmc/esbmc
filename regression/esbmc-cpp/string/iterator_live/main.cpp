#include <string>
#include <cassert>

int main()
{
  std::string s("abc");
  int n = 0;
  for (std::string::iterator it = s.begin(); it != s.end(); ++it)
    n += *it - 'a';
  assert(n == 3);
  std::string::iterator last = s.end() - 1;
  assert(*last == 'c');
  s += "de";
  assert(*s.begin() == 'a' && *(s.end() - 1) == 'e');
  std::string::const_iterator c = s.begin();
  assert(*(c + 1) == 'b');
  return 0;
}
