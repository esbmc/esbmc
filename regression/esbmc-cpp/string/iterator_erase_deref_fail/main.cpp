#include <string>

int main()
{
  std::string s("abcd");
  std::string::iterator it = s.begin() + 2;
  s.erase(s.begin() + 1, s.end());
  return *it;
}
