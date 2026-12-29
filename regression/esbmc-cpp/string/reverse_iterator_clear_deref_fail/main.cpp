#include <string>

int main()
{
  std::string s("abc");
  std::string::reverse_iterator it = s.rbegin();
  s.clear();
  return *it;
}
