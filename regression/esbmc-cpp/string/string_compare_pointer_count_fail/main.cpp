#include <cassert>
#include <string>

int main()
{
  std::string s("abc");
  assert(s.compare(0, 2, "abx", 2) != 0);
}
