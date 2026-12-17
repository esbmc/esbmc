#include <string>

int main()
{
  std::string s("abc");
  std::string::const_iterator it = s.begin();
  s.clear();
  return *it;
}
