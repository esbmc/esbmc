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

  std::string::const_iterator first = t.begin();
  it = t.erase(first);
  assert(*it == 'd' && t == "d");
  first = t.begin();
  std::string::const_iterator last = t.end();
  t.erase(first, last);
  assert(t.empty());
}
