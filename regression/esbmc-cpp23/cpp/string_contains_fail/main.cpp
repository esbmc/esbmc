#include <cassert>
#include <string>

int main()
{
  std::string s = "abc";
  assert(s.contains("ac"));
}
