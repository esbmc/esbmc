#include <string>

int main()
{
  std::string s("abc");
  std::string::iterator it = s.begin();
  s.clear();
  return *it;
}
