#include <string>

int main()
{
  std::string s("abc");
  return s.compare(4, 0, "x");
}
