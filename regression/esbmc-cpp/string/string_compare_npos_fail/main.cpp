#include <cassert>
#include <string>

int main()
{
  std::string s("abc");
  assert(s.compare(1, std::string::npos, "bc") != 0);
}
