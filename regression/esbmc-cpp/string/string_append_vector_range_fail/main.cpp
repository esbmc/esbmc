#include <cassert>
#include <string>
#include <vector>

int main()
{
  std::vector<char> chars = {'a', 'b', 'c'};
  std::string s("x");
  s.append(chars.begin(), chars.end());
  assert(s == "xab");
}
