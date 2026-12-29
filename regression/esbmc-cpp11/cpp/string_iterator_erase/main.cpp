#include <cassert>
#include <algorithm>
#include <string>

int main()
{
  std::string s = "aXbX";
  for (std::string::iterator it = s.begin(); it != s.end();)
  {
    if (*it == 'X')
      it = s.erase(it);
    else
      ++it;
  }
  assert(s == "ab");

  // Nothing to remove, so the range is empty.
  s.erase(std::remove(s.begin(), s.end(), 'x'), s.end());
  assert(s == "ab");

  std::string t = "abcd";
  std::string::iterator it = t.erase(t.begin() + 1, t.begin() + 3);
  assert(*it == 'd' && t == "ad");
}
