#include <string>

int main()
{
  std::string s("yz");
  s.insert(1, "ab", std::string::npos);
  return 0;
}
