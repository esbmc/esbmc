#include <string>
int main()
{
  std::string s("abc");
  std::string::iterator it = s.begin();
  s.erase(1, 1);
  return *it;
}
