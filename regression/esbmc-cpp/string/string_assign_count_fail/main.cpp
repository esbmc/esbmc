#include <cassert>
#include <string>

int main()
{
  std::string s;
  s.assign("x", 1);
  assert(s.size() == 2);
  return 0;
}
